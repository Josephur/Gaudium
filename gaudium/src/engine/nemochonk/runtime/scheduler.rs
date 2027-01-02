//! Multi-user pipelined scheduler for NemoChonk across `N >= 1` card stages.
//!
//! Keeps every card stage in the `0..N` pipeline busy simultaneously with a different
//! user's step or chunked prompt tile:
//! - **Multi-user pipeline filling:** up to `N` microbatches (one per card stage) can be
//!   in flight concurrently across the chain (`0 -> 1 -> ... -> N - 1`), so while card 3
//!   finishes user A's decode step, cards 2, 1, and 0 are already executing users B, C, D.
//! - **Single-user long-prompt pipelining:** a long prompt is chunked into `tile_rows`-wide
//!   tiles that stream consecutively down the pipeline (tile `k` on card 3 while tiles `k+1`,
//!   `k+2`, `k+3` run on cards 2, 1, 0), utilizing all `N` cards even for one user.
//! - **Long prompts beside short replies:** chunked prefill tiles interleave with pending
//!   decode microbatches (decode priority with bounded prefill starvation guard), so short
//!   replies stream smoothly without stalling behind a 1M-token prompt.
//! - **Clean cancellation & streaming:** each token and prompt-read progress update streams
//!   immediately via `LaneOut`; cancelling a lane suppresses new submissions, lets in-flight
//!   microbatches drain without hanging any stage, resets that lane cleanly on all `N` cards,
//!   and releases the lane for the next waiting user.
//! - **Drafter integration:** plugs directly into either on-card built-in MTP + host
//!   `SuffixLookup` or the generic [`NemoDrafter`] slot while preserving exact token-for-token
//!   equivalence with `K = 0` under greedy and host-picked sampling.

mod batching;
mod observations;
mod waves;
use crate::engine::multi_card::worker::Observation;
pub(crate) mod host;
use crate::engine::shared::tier_report::TierReport;

use super::drafter::{
    longest_lookup, verify_draft_block, DraftContext, DrafterKind, NemoDrafter, NullDrafter, VerifyOutcome,
};
use crate::engine::direct_image::ImageLimits;
use crate::engine::direct_lanes::{LanePace, Way};
use crate::engine::direct_row_list;
use crate::engine::host_pick::{takes_lists, Picker};
use crate::engine::multi_card::lane_spread::EntryPace;
use crate::engine::nemochonk::block::{LaneStepSlice, TileArgs};
use crate::engine::nemochonk::cards::decode_stage_join::packed::PACKED_MAX_ROWS;
use crate::engine::nemochonk::cards::prefill_cache::TileOptions;
use crate::engine::nemochonk::cards::transport::HopTiming;
use crate::engine::nemochonk::cards::worker::{
    pump_card_peer, CardCluster, DraftRequest, DraftSampleSpec, LaneNote, Outcome, Scores, WorkerCmd, WorkerReply,
};
use crate::engine::nemochonk::vision::pixtral_image_positions;
use crate::engine::shared::prefix_cache::{pixel_digest, PrefixStats};
use crate::engine::shared::spec::lookup::{prompt_lookup_min, SuffixLookup};
use crate::engine::shared::spec::DraftTokens;
use crate::engine::shared::fork_record::ForkRecord;
use crate::engine::{
    FeedHead, GenParams, GenReport, LaneDone, LaneFeed, LaneJob, LaneOut, LaneSteps, LaneView,
};
use crate::live_profile::{self, Phase};
use crate::vision::kept::KeptImages;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

/// Optional per-engine vision state handed into the scheduler when the loaded NemoChonk cluster
/// owns a resident Pixtral vision tower.
pub(crate) struct VisionRuntime<'a> {
    pub spec: &'a VisionSpec,
    pub limits: ImageLimits,
    pub decoder_dim: usize,
    pub kept: &'a mut KeptImages,
}

/// Computes content + post-resize grid digests for every prepared image in a request so two
/// distinct images of identical dimensions (producing identical `[IMG]` tokens) never collide
/// in `PrefixTracker`.
fn request_image_digests(images: &[PreparedImage]) -> Vec<[u64; 2]> {
    images
        .iter()
        .map(|im| pixel_digest(&im.pixels, (im.grid_h, im.grid_w)))
        .collect()
}

/// 64-bit FNV-1a digest of a BF16 vision embedding tensor for runtime diagnostics.
fn bf16_slice_digest(xs: &[u16]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in xs {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Whether a request needs full logits read back to the host for sampling, penalties,
/// logit bias, constrained grammar, teacher forcing, or logprob capture.
pub(crate) fn needs_host_pick(p: &GenParams) -> bool {
    p.temperature > 0.0 || p.host_picked() || p.logprobs.is_some() || p.force_tokens.is_some()
}

/// Converts a single FP32 logit row into BF16, failing closed on any NaN or infinite score.
#[cfg(test)]
fn checked_f32_to_bf16(row: &[f32]) -> Result<Vec<u16>, String> {
    let mut out = Vec::with_capacity(row.len());
    for &v in row {
        if !v.is_finite() {
            return Err("nonfinite logit row".to_owned());
        }
        out.push(crate::fp8::f32_to_bf16_rne(v));
    }
    Ok(out)
}

/// How a newly admitted prompt matches a free lane's cached READ-only state.
///
/// NemoChonk's routed experts may use distinct arithmetic for prompt reading (`RunTile`) and
/// token writing (`RunStep`). A kept chat may therefore resume **only** at a position that was
/// READ as prompt, never inside or behind tokens the model wrote; any prior reply included in
/// a subsequent turn is re-read via `RunTile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixMatch {
    /// No reusable READ checkpoint; lane must be reset before prefill.
    None,
    /// Prompt strictly extends a saved READ-only prompt-end host-RAM checkpoint (requires
    /// `WorkerCmd::RestoreLaneCheckpoint` across all stages before prefill).
    PromptCheckpoint { reused: usize },
}

impl PrefixMatch {
    pub fn reused(self) -> usize {
        match self {
            Self::None => 0,
            Self::PromptCheckpoint { reused } => reused,
        }
    }
}

/// One saved READ-only prompt-end checkpoint: exact prompt token IDs plus the content+size
/// digests of every image inside that prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SavedPrompt {
    tokens: Vec<i32>,
    image_digests: Vec<[u64; 2]>,
    /// Leading MTP cache slots `0..mtp_until` card `N - 1` holds of this prompt.
    mtp_until: usize,
    /// The token in the last of them, slot `tokens.len() - 1`: the first one after this prompt.
    mtp_next: Option<i32>,
}

impl SavedPrompt {
    /// How many leading MTP slots stay right when `prompt` goes on from here. Slot `p` holds the
    /// token at `p + 1`, so the last slot belongs to one next token only.
    // TODO(proof #1217): every slot below the result was written with this prompt's own
    // tokens, and the result is at most `tokens.len()`.
    fn mtp_slots_for(&self, prompt: &[i32]) -> usize {
        let len = self.tokens.len();
        if self.mtp_until >= len && (self.mtp_next.is_none() || self.mtp_next != prompt.get(len).copied()) {
            return len.saturating_sub(1);
        }
        self.mtp_until.min(len)
    }

    fn matched_by(&self, prompt: &[i32], image_digests: &[[u64; 2]]) -> bool {
        !self.tokens.is_empty()
            && prompt.len() > self.tokens.len()
            && prompt.starts_with(&self.tokens)
            && image_digests.starts_with(&self.image_digests)
    }

    fn extended_by(&self, other: &Self) -> bool {
        !self.tokens.is_empty()
            && other.tokens.starts_with(&self.tokens)
            && other.image_digests.starts_with(&self.image_digests)
    }
}

/// Default per-lane READ checkpoint cap shared by [`PrefixTracker`] and `DirectStageBackend`:
/// retains up to 4 READ checkpoints per lane (earliest 2 + latest 2, covering Turn 1's pre-end &
/// prompt-end plus the latest turn's pre-end & prompt-end in worker host RAM, 0 extra HBM).
pub(crate) const MAX_LANE_READ_CHECKPOINTS: usize = 4;

/// Deterministically prunes `map` to at most `cap.max(1)` ordered checkpoints, retaining the
/// earliest `head = cap / 2` keys and latest `cap - head` keys.
// TODO(proof #1217): `prune_checkpoint_keys` bounds `map.len() <= cap.max(1)` and retains
// identical READ checkpoint key sets across `PrefixTracker` and every stage worker.
pub(crate) fn prune_checkpoint_keys<K: Ord + Copy, V>(map: &mut BTreeMap<K, V>, cap: usize) {
    let cap = cap.max(1);
    if map.len() <= cap {
        return;
    }
    let head = cap / 2;
    let tail = cap - head;
    let keys: Vec<K> = map.keys().copied().collect();
    let drop_end = keys.len() - tail;
    for k in &keys[head..drop_end] {
        map.remove(k);
    }
}

/// Tail width (tokens) below which a single memory-bandwidth-bound forward pass is cheaper than
/// splitting the final prompt tile for a closer pre-end checkpoint. When a full `tile_rows` tile
/// leaves `<= PRE_END_TAIL_THRESHOLD` tokens remaining (e.g., `8,201 = 8*1024 + 9`), the pre-end
/// checkpoint is saved right at the full-tile boundary with zero extra tiles; larger partial final
/// tails (`PRE_END_TAIL_THRESHOLD < remain < tile_rows`, e.g., `128K`/`256K`/`1M` tails of
/// `991..=1013` tokens) split into `(remain - tail) + tail` (`tail` in `1..=2`).
pub(crate) const PRE_END_TAIL_THRESHOLD: usize = 32;

/// Opt-in canonical partial-tail prefill bucketing (`0` default, `1` enabled).
pub const PREFILL_BUCKETS_ENV: &str = "GAUDIUM_NEMO_PREFILL_BUCKETS";

pub(crate) const MASK_TAIL_ENV: &str = "GAUDIUM_NEMO_PREFILL_MASK_TAIL";

// TODO(proof #1217): reject every present value other than the literal 0 or 1 before admission.
pub(crate) fn parse_mask_tail(raw: Option<&str>, automatic: bool) -> Result<bool, String> {
    match raw {
        None => Ok(automatic),
        Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("{MASK_TAIL_ENV} expects 0 or 1, got {other:?}")),
    }
}

pub(crate) fn mask_tail_from_env() -> Result<bool, String> {
    let raw = std::env::var_os(MASK_TAIL_ENV);
    parse_mask_tail(raw.as_ref().map(|v| v.to_string_lossy()).as_deref(), false)
}

/// The longest prompt tile that pads its rows: one chunk of the mixers.
pub(crate) const MASKED_MAX_ROWS: usize = 1_024;

/// Keep wire lengths logical. A resumed partial GDP chunk takes one short reading
/// program, then all wide tiles start on a chunk boundary.
// TODO(proof #1217): every checkpoint follows real rows and strictly precedes the end.
// TODO(proof #1217): with `rest`, a masked prompt runs tiles of `width`, of `rest` and one
// padded tile of at most 1,024 rows, and no other width above 16 rows.
pub(crate) fn plan_prompt_tile(
    start: usize, len: usize, width: usize, save: bool, buckets: bool, mask: bool, rest: Option<usize>,
) -> (usize, bool) {
    if !mask {
        return plan_next_prompt_tile_with_buckets(start, len, width, save, buckets);
    }
    let left = len.saturating_sub(start);
    let align = (16 - start % 16) % 16;
    // One padded tile has at most 1,024 rows. Below a wider tile the prompt first takes tiles of
    // the resident narrower width (`rest`), or without one the largest power of two of its rows,
    // which is a whole program of its own.
    let whole = if left < width && left > MASKED_MAX_ROWS { rest.unwrap_or(1 << left.ilog2()) } else { left };
    let take = whole.min(width).min(if align == 0 || left <= 16 { left } else { align });
    // Keep a pre-end checkpoint on a one-tile partial prompt when requested. The
    // last token then uses the reading decode program, never a second wide pass.
    if save && start == 0 && take == left && left > PRE_END_TAIL_THRESHOLD && left < width {
        return (left - 1, true);
    }
    // The checkpoint goes before the tile that ends the prompt. With a resident narrower width
    // that tile is a full one or the padded one, not any rest below a full tile.
    let after = left - take;
    let ends_next = if rest.is_some() { after == width || after <= MASKED_MAX_ROWS } else { after <= width };
    (take, save && take > 0 && left > take && ends_next && len > PRE_END_TAIL_THRESHOLD)
}

/// Canonical reusable partial-tail tile widths (descending) for `GAUDIUM_NEMO_PREFILL_BUCKETS=1`.
///
/// - Wide buckets (`2,048` and `1,024` only below a larger `GAUDIUM_NEMO_PREFILL_TILE`, then
///   `512, 256, 128, 64, 32`) are 16-aligned powers of two that hit `prefill_cache`
///   and `wide_moe_cache`.
/// - Short buckets (`16, 4, 1`) hit `decode_cache` (`ExpertClass::Reading`), eliminating one-off
///   uncached host DAG compilations across arbitrary prompt lengths `1..1M`.
pub const CANONICAL_PREFILL_TAIL_BUCKETS: [usize; 10] = [2_048, 1_024, 512, 256, 128, 64, 32, 16, 4, 1];

/// Canonical wide prefill widths (`>= 32`, 16-aligned powers of two) served by `prefill_cache`.
pub const CANONICAL_WIDE_PREFILL_BUCKETS: [u32; 7] = [2_048, 1_024, 512, 256, 128, 64, 32];

/// Canonical short prefill widths (`<= 16`) served by `decode_cache` (`ExpertClass::Reading`).
pub const CANONICAL_SHORT_PREFILL_BUCKETS: [u32; 3] = [16, 4, 1];

/// Canonical small tile widths usable at unaligned `start % 16 != 0` positions to reach the next
/// 16-token chunk boundary before wide `prefill_cache` tiles run.
pub const CANONICAL_UNALIGNED_BUCKETS: [usize; 2] = [4, 1];

/// Returns whether `rows` is one of the canonical wide `prefill_cache` widths (`32..=2,048`; a full
/// tile of 4,096 rows is the stage's own width).
pub const fn is_canonical_wide_prefill_rows(rows: u32) -> bool {
    matches!(rows, 32 | 64 | 128 | 256 | 512 | 1_024 | 2_048)
}

/// Parses `GAUDIUM_NEMO_PREFILL_BUCKETS` (`None` / `"0"` / `"false"` = off, `"1"` / `"true"` = on;
/// any other value, including empty string, fails closed before opening any card).
// TODO(proof #1217): only unset, 0/false, and 1/true are accepted; any invalid value is
// refused before a card is opened.
pub fn parse_prefill_buckets_env(raw: Option<&str>) -> Result<bool, String> {
    match raw {
        None => Ok(false),
        Some(v) => {
            let trimmed = v.trim();
            if trimmed == "0" || trimmed.eq_ignore_ascii_case("false") {
                Ok(false)
            } else if trimmed == "1" || trimmed.eq_ignore_ascii_case("true") {
                Ok(true)
            } else {
                Err(format!("{PREFILL_BUCKETS_ENV} is 0 or 1, not {v:?}"))
            }
        }
    }
}

/// Reads and validates `GAUDIUM_NEMO_PREFILL_BUCKETS` from the process environment.
pub fn prefill_buckets_from_env() -> Result<bool, String> {
    let raw = std::env::var_os(PREFILL_BUCKETS_ENV);
    parse_prefill_buckets_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// Short pipelines need enough independent tiles to occupy the later cards.
/// Keep the negotiated border allocation and the full width for long requests.
// TODO(proof #1217): this changes only the next tile limit, always within the allocated border.
fn prompt_width(stages: usize, length: usize, capacity: usize) -> usize {
    if stages > 1 && length <= 16_384 && capacity > 1024 {
        1024
    } else {
        capacity
    }
}

#[test]
fn short_multi_card_prompts_fill_the_pipeline() {
    for cap in [2048, 4096] {
        assert_eq!(prompt_width(1, 8192, cap), cap);
        assert_eq!(prompt_width(4, 16385, cap), cap);
        let rows = |cards, length| SchedulerConfig::for_cluster(1, 1 << 20, cap as u32, cards).rows_per_tile(length, 0);
        assert_eq!([rows(1, 8192), rows(4, 16384), rows(4, 16385)], [cap as u32, 1024, cap as u32]);
        assert_eq!(
            SchedulerConfig::for_cluster(1, 1 << 20, cap as u32, 4).rows_per_tile(131_072, 122_880),
            cap as u32,
            "fixed-width multi-card layouts keep their existing length rule untouched"
        );
        let two_res_tiles = TileOptions {
            split: crate::engine::nemochonk::cards::prefill_cache::MixerSplit::Loop,
            slot_h: 64,
            pool_pin: true,
            pool_pages: crate::engine::nemochonk::cards::prefill_cache::pool_pages(96 << 20),
            ..TileOptions::default()
        };
        let two_res_cfg = SchedulerConfig::for_cluster(1, 262_144, 4_096, 4)
            .with_adaptive_tile(true)
            .with_tiles(two_res_tiles);
        for short_len in [1_024, 8_192, 32_768, 65_536] {
            assert_eq!(two_res_cfg.rows_per_tile(short_len, 0), 1_024, "short/medium {short_len}");
        }
        for long_len in [65_537, 98_304, 131_072, 250_000] {
            assert_eq!(two_res_cfg.rows_per_tile(long_len, 0), 4_096, "long {long_len}");
        }
        assert_eq!(two_res_cfg.rows_per_tile(131_072, 100_000), 1_024, "cached prefix leaving <=64K unread");
        assert_eq!(two_res_cfg.rows_per_tile(250_000, 131_072), 4_096, "cached prefix leaving >64K unread");
        for length in [8192, 16384, 8191] {
            let width = prompt_width(4, length, cap);
            let mut at = 0;
            let mut tiles = 0;
            while at < length {
                let (take, _) = plan_next_prompt_tile_with_buckets(at, length, width, false, false);
                assert!(take > 0 && take <= 1024);
                at += take;
                tiles += 1;
            }
            assert_eq!((at, tiles), (length, length.div_ceil(1024)));
        }
    }
    assert_eq!(prompt_width(4, 8192, 512), 512);
}

/// Returns the next canonical tile width (`1 <= step <= remain.min(tile_rows)`) for
/// `GAUDIUM_NEMO_PREFILL_BUCKETS=1`:
/// - When `start % 16 != 0` (e.g. after restoring an unaligned prefix checkpoint), emits small
///   canonical buckets from `[4, 1]` up to the next 16-token chunk boundary so all subsequent
///   wide tiles (`>= 32`) are 16-aligned and hit `prefill_cache`.
/// - When `start % 16 == 0` and `remain >= tile_rows`, emits a full `tile_rows` tile.
/// - When `start % 16 == 0` and `remain < tile_rows`, emits the largest bucket in
///   [`CANONICAL_PREFILL_TAIL_BUCKETS`] fitting `remain`.
// TODO(proof #1217): for `remain > 0 && tile_rows > 0`, `1 <= step <= remain.min(tile_rows)`,
// every wide step (`step >= 32`) has `start % 16 == 0 && step % 16 == 0`, and whenever
// `tile_rows >= 16` every partial step (`step < tile_rows`) lies in `CANONICAL_PREFILL_TAIL_BUCKETS`.
pub(crate) fn canonical_tile_step(start: usize, remain: usize, tile_rows: usize) -> usize {
    if remain == 0 || tile_rows == 0 {
        return 0;
    }
    if tile_rows < 16 {
        return remain.min(tile_rows);
    }
    let rem_in_chunk = start % 16;
    if rem_in_chunk != 0 {
        let to_align = 16 - rem_in_chunk;
        let cap = remain.min(to_align).min(tile_rows);
        return CANONICAL_UNALIGNED_BUCKETS
            .into_iter()
            .find(|&b| b <= cap)
            .unwrap_or(1);
    }
    if remain >= tile_rows {
        return tile_rows;
    }
    CANONICAL_PREFILL_TAIL_BUCKETS
        .into_iter()
        .find(|&b| b <= remain)
        .unwrap_or(1)
}

/// Plans `(take_rows, save_pre_end_checkpoint_after)` for the next prompt tile, using canonical
/// partial-tail buckets when `prefill_buckets` is enabled and delegating identically to
/// [`plan_next_prompt_tile`] when disabled.
// TODO(proof #1217): `1 <= take <= remain.min(tile_rows)` when `remain > 0`; when
// `prefill_buckets` is true and `tile_rows >= 16`, every emitted tile is either `tile_rows` or in
// `CANONICAL_PREFILL_TAIL_BUCKETS`, every wide tile (`>= 32`) starts at `start % 16 == 0`, and
// `save_after` implies `0 < start + take < prompt_len`.
pub(crate) fn plan_next_prompt_tile_with_buckets(
    start: usize,
    prompt_len: usize,
    tile_rows: usize,
    save_pre_end: bool,
    prefill_buckets: bool,
) -> (usize, bool) {
    if !prefill_buckets {
        return plan_next_prompt_tile(start, prompt_len, tile_rows, save_pre_end);
    }
    let remain = prompt_len.saturating_sub(start);
    if remain == 0 || tile_rows == 0 {
        return (0, false);
    }
    let step = canonical_tile_step(start, remain, tile_rows);
    if !save_pre_end || prompt_len <= PRE_END_TAIL_THRESHOLD {
        return (step, false);
    }
    // Single-bucket prompt in `{64, 128, 256, 512}` starting at 0: split into two half-size
    // canonical wide buckets (`{32, 64, 128, 256}`) so identical repeats still retain a strictly
    // pre-end READ checkpoint without ever emitting a non-canonical tail width.
    if start == 0
        && step == remain
        && remain > PRE_END_TAIL_THRESHOLD
        && remain < tile_rows
        && (remain / 2).is_multiple_of(16)
        && CANONICAL_PREFILL_TAIL_BUCKETS.contains(&(remain / 2))
    {
        return (remain / 2, true);
    }
    let next_start = start + step;
    let after_remain = remain - step;
    let save_after = after_remain > 0
        && canonical_tile_step(next_start, after_remain, tile_rows) == after_remain;
    (step, save_after)
}

/// Whether the `left` rows behind a tile are read by one program: a few rows, a full tile, or a
/// power of two below a tile wider than [`CANONICAL_TAIL_TILE_ROWS`].
fn reads_the_rest_whole(left: usize, width: usize) -> bool {
    left <= PRE_END_TAIL_THRESHOLD.min(width)
        || left == width
        || (width > CANONICAL_TAIL_TILE_ROWS && left <= CANONICAL_TAIL_TILE_ROWS && left.is_power_of_two())
}

/// Plans `(take_rows, save_pre_end_checkpoint_after)` for the next prompt tile starting at `start`
/// of a `prompt_len`-token prompt with `tile_rows` tile width.
///
/// When `save_pre_end` is true, ensures a strictly-shorter READ checkpoint (`0 < pos < prompt_len`)
/// is saved before the final prompt tile whenever `prompt_len > PRE_END_TAIL_THRESHOLD` (or the
/// prompt spans more than one `tile_rows` tile) so identical repeat prompts (e.g. K=0 follow-ups
/// or regenerations) reuse cached prefix state while still running the final prompt tail for live
/// logits and MTP anchor hidden states:
/// - Full `tile_rows` chunks are never downgraded to uncached widths (preserving `prefill_cache`
///   `T = 1,024` hits); when the remaining tail after a full chunk is at most
///   `PRE_END_TAIL_THRESHOLD.min(tile_rows)` or another full `tile_rows` chunk, the checkpoint is
///   saved right at `start + tile_rows` with zero extra tiles.
/// - Extended tiles preserve a power-of-two remainder by saving at the prior tile boundary,
///   or halfway through a single partial prompt.
/// - Other partial final tails (`PRE_END_TAIL_THRESHOLD < remain < tile_rows`) split into
///   `(remain - tail) + tail` with `tail = 2` whenever `(remain - 1).is_multiple_of(16)`
///   (avoiding a one-off multiple-of-16 `prefill_cache` miss) and `tail = 1` otherwise.
/// Canonical chunk width used to decompose partial tails `< tile_rows` when `tile_rows > 1,024`
/// (e.g., `TILE=2048/4096/8192`), preventing one-off `> 1,024`-row non-canonical tails such as
/// `3,071` (`31,744 % 4,096 - 1`) or `7,167` (`31,744 % 8,192 - 1`) from triggering uncached
/// mixer runs and `10..28` cold wide-MoE compiles.
pub(crate) const CANONICAL_TAIL_TILE_ROWS: usize = 1_024;

// TODO(proof #1217): `1 <= take <= remain.min(tile_rows)` when `remain > 0`; if
// `save_after` is true then `0 < start + take < prompt_len` (strictly pre-end), full `tile_rows`
// tiles are never split into uncached sub-widths, when `tile_rows > CANONICAL_TAIL_TILE_ROWS`
// every partial tail `< tile_rows` emits only `CANONICAL_TAIL_TILE_ROWS` (`1,024`) chunks plus
// at most one `< 1,024` remainder (zero `> 1,024` non-canonical tiles), and short tails
// `<= PRE_END_TAIL_THRESHOLD` never incur an extra tile launch.
pub(crate) fn plan_next_prompt_tile(
    start: usize,
    prompt_len: usize,
    tile_rows: usize,
    save_pre_end: bool,
) -> (usize, bool) {
    let remain = prompt_len.saturating_sub(start);
    if remain == 0 || tile_rows == 0 {
        return (0, false);
    }
    let tail_unit = CANONICAL_TAIL_TILE_ROWS.min(tile_rows);
    if !save_pre_end {
        if remain >= tile_rows {
            return (tile_rows, false);
        }
        if tile_rows > CANONICAL_TAIL_TILE_ROWS && remain > CANONICAL_TAIL_TILE_ROWS {
            return (CANONICAL_TAIL_TILE_ROWS, false);
        }
        return (remain, false);
    }
    if remain > tile_rows {
        let take = tile_rows;
        let after_remain = remain - take;
        let save_after = reads_the_rest_whole(after_remain, tile_rows);
        return (take, save_after);
    }
    if remain == tile_rows {
        return (remain, false);
    }
    if tile_rows > CANONICAL_TAIL_TILE_ROWS && remain > CANONICAL_TAIL_TILE_ROWS {
        let take = CANONICAL_TAIL_TILE_ROWS;
        let after_remain = remain - take;
        let save_after = reads_the_rest_whole(after_remain, tile_rows);
        return (take, save_after);
    }
    if remain <= PRE_END_TAIL_THRESHOLD || remain == tail_unit {
        return (remain, false);
    }
    if tile_rows > 1024 && remain.is_power_of_two() {
        // A previous full tile already offered a checkpoint. A single
        // partial prompt can instead use two equal aligned programs.
        return if start == 0 { (remain / 2, true) } else { (remain, false) };
    }
    let tail = if (remain - 1).is_multiple_of(16) {
        2
    } else {
        1
    };
    (remain - tail, true)
}

/// Returns the image digests covering every image whose first `[IMG]` token lies strictly before
/// checkpoint position `pos`, ensuring any image wholly or partially read by `pos` must match
/// exactly before a later request may reuse `pos`.
// TODO(proof #1217): every image with any token `< pos` has its digest included in the
// saved checkpoint at `pos`, preventing equal-dimension distinct images from colliding.
fn digests_before(digests: &[[u64; 2]], starts: &[u64], pos: usize) -> Vec<[u64; 2]> {
    digests
        .iter()
        .zip(starts.iter())
        .filter(|(_, &first_pos)| first_pos < pos as u64)
        .map(|(&d, _)| d)
        .collect()
}

/// Tracks committed per-lane READ-only prompt checkpoints saved in worker host RAM (0 extra HBM).
/// Generated (WRITING-class) tokens are NEVER stored or matched: every resumed chat restores a
/// READ-class prompt checkpoint and re-reads any assistant reply + new user tokens through
/// `RunTile`, keeping replies identical across reading/writing arithmetic splits and across
/// `[THINK]...[/THINK]` stripping.
///
/// Defaults to holding up to [`MAX_LANE_READ_CHECKPOINTS`] (`4`) READ checkpoints per lane
/// (earliest 2 + latest 2: first prompt's pre-end & end, plus latest turn prompt's pre-end & end)
/// so both multi-turn continuations AND identical repeat prompts (K=0 / regeneration) reuse cached
/// prefix state.
#[derive(Clone, Debug)]
pub struct PrefixTracker {
    pub(crate) host: Option<host::Host>,
    pub(crate) monitor: Option<std::sync::Arc<std::sync::Mutex<host::PersistenceStats>>>,
    held_checkpoints: Vec<BTreeMap<usize, SavedPrompt>>,
    max_checkpoints_per_lane: usize,
    dirty: Vec<bool>,
    stats: PrefixStats,
}

impl PrefixTracker {
    pub fn new(max_lanes: usize, tile_rows: u32) -> Self {
        Self {
            host: None,
            monitor: None,
            held_checkpoints: vec![BTreeMap::new(); max_lanes],
            max_checkpoints_per_lane: MAX_LANE_READ_CHECKPOINTS,
            dirty: vec![false; max_lanes],
            stats: PrefixStats {
                slots: max_lanes as u64,
                tile: u64::from(tile_rows),
                ..PrefixStats::default()
            },
        }
    }

    /// Configures how many READ checkpoints are retained per lane (`1..=4`; default `4` enables
    /// pre-end + prompt-end checkpoints for both Turn 1 and the latest turn; `1..=2` retains only
    /// prompt-end checkpoints).
    pub fn with_max_checkpoints(mut self, cap: usize) -> Self {
        self.max_checkpoints_per_lane = cap.clamp(1, MAX_LANE_READ_CHECKPOINTS);
        self
    }

    pub(crate) fn saves_pre_end_checkpoints(&self) -> bool {
        self.max_checkpoints_per_lane >= 3
    }

    pub fn stats(&self) -> &PrefixStats {
        &self.stats
    }

    /// Picks the best free lane for a text-only `prompt`.
    pub fn pick_free_lane(
        &self,
        lanes_busy: &[bool],
        prompt: &[i32],
        enable_reuse: bool,
    ) -> Option<(usize, PrefixMatch, usize)> {
        self.pick_free_lane_with_images(lanes_busy, prompt, &[], enable_reuse)
    }

    /// Picks the best free lane for `(prompt, image_digests)`. When `enable_reuse` is true,
    /// prefers the free lane holding the longest saved READ-only checkpoint strictly shorter than
    /// `prompt` whose prompt tokens AND image digests are a prefix of the new request; otherwise
    /// prefers an empty free lane so other cached checkpoints stay intact.
    // TODO(proof #1217): prove PrefixTracker NEVER stores or matches any generated
    // (decoded / WRITING-class) token, two distinct images of equal size NEVER share a match, and
    // PrefixTracker's per-lane checkpoint key set is always a subset of (and at default cap equal
    // to) every stage worker's saved READ checkpoint keys; every
    // `PrefixMatch::PromptCheckpoint { reused }` implies `!dirty[lane]`, `0 < reused < prompt.len()`,
    // `prompt.starts_with(saved.tokens)`, and `image_digests.starts_with(saved.image_digests)`.
    pub fn pick_free_lane_with_images(
        &self,
        lanes_busy: &[bool],
        prompt: &[i32],
        image_digests: &[[u64; 2]],
        enable_reuse: bool,
    ) -> Option<(usize, PrefixMatch, usize)> {
        let mut best_reuse: Option<(usize, PrefixMatch)> = None;
        let mut best_lcp = 0usize;
        let mut first_empty: Option<usize> = None;
        let mut first_free: Option<usize> = None;

        for (lane, &busy) in lanes_busy.iter().enumerate() {
            if busy {
                continue;
            }
            if first_free.is_none() {
                first_free = Some(lane);
            }
            let Some(ckpts) = self.held_checkpoints.get(lane) else {
                continue;
            };
            if ckpts.is_empty() && first_empty.is_none() {
                first_empty = Some(lane);
            }
            for sp in ckpts.values() {
                let lcp = sp.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                best_lcp = best_lcp.max(lcp);
                if enable_reuse
                    && !self.dirty.get(lane).copied().unwrap_or(true)
                    && sp.matched_by(prompt, image_digests)
                {
                    let reused = sp.tokens.len();
                    let replace = match best_reuse {
                        None => true,
                        Some((_, prev)) => reused > prev.reused(),
                    };
                    if replace {
                        best_reuse = Some((lane, PrefixMatch::PromptCheckpoint { reused }));
                    }
                }
            }
        }

        if let Some((lane, matched)) = best_reuse {
            Some((lane, matched, best_lcp))
        } else {
            let lane = first_empty.or(first_free)?;
            Some((lane, PrefixMatch::None, best_lcp))
        }
    }

    pub fn record_admit(
        &mut self,
        lane: usize,
        prompt_len: usize,
        matched: PrefixMatch,
        lcp: usize,
    ) {
        let reused = matched.reused();
        self.stats.requests += 1;
        self.stats.last_prompt_rows = prompt_len as u64;
        self.stats.last_reused_rows = reused as u64;
        self.stats.last_lcp = lcp as u64;
        if let Some(ckpts) = self.held_checkpoints.get_mut(lane) {
            match matched {
                PrefixMatch::PromptCheckpoint { .. } => {
                    self.stats.hits += 1;
                    self.stats.reused_rows += reused as u64;
                    // Keep tracker state in lockstep with worker `checkpoints.retain(|&k, _| k <= pos)`.
                    ckpts.retain(|&k, _| k <= reused);
                }
                PrefixMatch::None => {
                    ckpts.clear();
                }
            }
        }
        if let Some(d) = self.dirty.get_mut(lane) {
            *d = false;
        }
        self.refresh_held_counts();
    }

    /// Saves ONLY a READ-class prompt checkpoint for a text-only `lane`.
    pub fn save_lane(&mut self, lane: usize, prompt_checkpoint: Option<Vec<i32>>) {
        self.save_lane_with_images(lane, prompt_checkpoint, Vec::new());
    }

    /// Saves ONLY a READ-class prompt checkpoint + image digests for `lane` (never generated
    /// tokens), pruning per-lane checkpoints with [`prune_checkpoint_keys`] in exact lockstep with
    /// `DirectStageBackend::save_lane_checkpoint`.
    pub fn save_lane_with_images(
        &mut self,
        lane: usize,
        prompt_checkpoint: Option<Vec<i32>>,
        image_digests: Vec<[u64; 2]>,
    ) {
        if let Some(ckpts) = self.held_checkpoints.get_mut(lane) {
            match prompt_checkpoint {
                Some(tokens) if !tokens.is_empty() => {
                    let sp = SavedPrompt { tokens, image_digests, ..SavedPrompt::default() };
                    ckpts.retain(|_, old| old.extended_by(&sp));
                    ckpts.insert(sp.tokens.len(), sp);
                    prune_checkpoint_keys(ckpts, self.max_checkpoints_per_lane);
                }
                _ => {
                    ckpts.clear();
                }
            }
        }
        if let Some(d) = self.dirty.get_mut(lane) {
            *d = false;
        }
        self.refresh_held_counts();
    }

    /// Leading MTP slots card `N - 1` still holds for `prompt` once the checkpoint at `reused` is
    /// back. The slots from there to `reused` are primed again before the prompt is read on.
    pub(crate) fn mtp_primed(&self, lane: usize, reused: usize, prompt: &[i32]) -> usize {
        self.held_checkpoints
            .get(lane)
            .and_then(|c| c.get(&reused))
            .map_or(0, |sp| sp.mtp_slots_for(prompt))
    }

    /// Notes at the end of a request which MTP slots it left behind for every checkpoint held of
    /// `lane`: `primed_until` slots, written from `history`.
    // TODO(proof #1217): a checkpoint counts a slot only if this request wrote it or
    // found it valid, so `mtp_until <= min(tokens.len(), primed_until)`.
    pub(crate) fn note_mtp_slots(&mut self, lane: usize, primed_until: usize, history: &[i32]) {
        if let Some(ckpts) = self.held_checkpoints.get_mut(lane) {
            for (&len, sp) in ckpts.iter_mut() {
                sp.mtp_until = primed_until.min(len);
                sp.mtp_next = history.get(len).copied().filter(|_| primed_until >= len);
            }
        }
    }

    pub fn clear_lane(&mut self, lane: usize) {
        if let Some(ckpts) = self.held_checkpoints.get_mut(lane) {
            ckpts.clear();
        }
        if let Some(d) = self.dirty.get_mut(lane) {
            *d = false;
        }
        self.refresh_held_counts();
    }

    pub fn mark_all_dirty(&mut self) {
        for ckpts in &mut self.held_checkpoints {
            ckpts.clear();
        }
        for d in &mut self.dirty {
            *d = true;
        }
        self.refresh_held_counts();
    }

    fn refresh_held_counts(&mut self) {
        let mut positions = 0u64;
        let mut rows = 0u64;
        for (ckpts, &d) in self.held_checkpoints.iter().zip(&self.dirty) {
            if !d && !ckpts.is_empty() {
                positions += ckpts.len() as u64;
                rows += ckpts.keys().next_back().copied().unwrap_or(0) as u64;
            }
        }
        self.stats.held_positions = positions;
        self.stats.held_rows = rows;
    }
}

/// Number of draft positions available after the anchor. One verify program has one raw
/// score format. Stop at the last FP32 row before the FP8 indexer switches to BF16, so a
/// larger bucket cannot change the scores of the leading rows in a straddling step.
// TODO(proof #1217): anchor + 1 + drafts stays within context and in the anchor's score format.
fn verify_draft_room(anchor: u64, max_ctx: u64) -> u64 {
    let edge = u64::from(crate::engine::nemochonk::sparse::DSA_SINGLE_STAGE_MAX);
    let end = if anchor < edge { max_ctx.min(edge) } else { max_ctx };
    end.saturating_sub(anchor).saturating_sub(1)
}

/// Whether a request takes drafts at all.
fn drafts_wanted(p: &GenParams) -> bool {
    !p.non_speculative && p.spec_k != Some(0) && p.draft_tokens != DraftTokens::Off
}

/// The widest draft a lane may verify after `anchor`, for every drafter: what the reply still needs, the room of
/// [`verify_draft_room`], and the request's own width.
// TODO(proof #1217): never more than `verify_draft_room(anchor, max_ctx)`, so K=0 and every drafter score a
// position in the same format.
fn draft_width_limit(remaining: usize, anchor: u64, max_ctx: u64, pinned: Option<u64>) -> usize {
    let to_usize = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
    remaining.saturating_sub(1)
        .min(to_usize(verify_draft_room(anchor, max_ctx)))
        .min(pinned.map_or(usize::MAX, to_usize))
}

/// The tokens of the MTP slots that a restore to `reused` leaves unwritten or written with another
/// next token (a request with K=0 never drafts the last slot, and a branch changes its token).
/// Empty when card `N - 1` holds them all.
// TODO(proof #1217): the slots `reused - result.len() .. reused` are exactly those the
// checkpoint does not hold for this prompt, and `reused < prompt.len()`.
fn mtp_gap_after_restore(
    cfg: &SchedulerConfig,
    prefix: &PrefixTracker,
    lane: usize,
    reused: usize,
    prompt: &[i32],
) -> Vec<i32> {
    if (cfg.builtin_mtp_depth == 0 && !prefix.host.as_ref().is_some_and(|h| h.mtp))
        || reused == 0 || reused >= prompt.len() {
        return Vec::new();
    }
    let primed = prefix.mtp_primed(lane, reused, prompt);
    prompt[primed + 1..=reused].to_vec()
}

/// Primes the slots before `reused` with `tokens` on card `N - 1`, from the hidden rows its
/// checkpoint kept.
fn prime_mtp_gap(step_seq: u64, lane: usize, reused: usize, tokens: Vec<i32>) -> Microbatch {
    Microbatch::MtpDraft {
        step_seq,
        request: DraftRequest {
            lane,
            anchor_pos: reused as u64,
            anchor_token: tokens.last().copied().unwrap_or(0),
            prime_tokens: tokens,
            depth: 0,
            eos_tokens: Vec::new(),
            sample: None,
        },
    }
}

/// One pipeline microbatch injected at stage 0 and processed sequentially by stages `0..N`
/// (or executed locally on rank `N - 1` for built-in MTP drafting).
#[derive(Clone, Debug)]
enum Microbatch {
    Host { cmd: Box<WorkerCmd>, reply: mpsc::Sender<WorkerReply> },
    /// Chunked prefill tile for a single lane.
    Tile {
        step_seq: u64,
        lane: usize,
        start_pos: u64,
        active_rows: u32,
        tile_rows: u32,
        tokens: Vec<i32>,
        /// Shifted prompt tokens carried to rank `N - 1` for online HBM MTP priming during
        /// prefill (empty when `builtin_mtp_depth == 0` or on 1-card last tiles).
        mtp_prime_tokens: Vec<i32>,
        /// Number of leading prompt rows in `[start_pos, start_pos + active_rows)` primed on-card
        /// on rank `N - 1` during this tile, advancing `active.mtp_primed_until` on completion.
        online_mtp_primed_rows: usize,
        /// True when this tile contains the very last token of the prompt (produces first reply token).
        is_last_prompt_tile: bool,
        want_logits: bool,
    },
    /// Decode or speculative-verify step for one lane (or a microbatch of ready decode lanes).
    Decode {
        step_seq: u64,
        lane: usize,
        start_pos: u64,
        anchor_token: i32,
        drafts: Vec<i32>,
        scores: Scores,
    },
    /// The whole scores of rows whose lists did not decide a token (card `N - 1` alone).
    ReadScores { step_seq: u64, lane: usize, first: u32, rows: u32 },
    /// Local card `N - 1` built-in MTP draft proposal (never traverses stages `0..N-2`).
    /// With `depth == 0` it drafts nothing and only primes `prime_tokens` up to `anchor_pos`.
    MtpDraft { step_seq: u64, request: DraftRequest },
    DraftBatch { step_seq: u64, requests: Vec<DraftRequest> },
    /// A single physical step. Only individual Decode items enter pending_compute.
    Packed(Vec<Microbatch>),
    /// Lane state reset broadcast across all stages (runs only when `in_flight == 0` for that lane).
    ResetLane { lane: usize },
    /// Lane speculative rollback broadcast across all stages.
    RollbackLane { lane: usize, accepted_pos: u64 },
    /// Save a lane's recurrent/conv state at prompt end `pos` into host RAM across all stages.
    SaveLaneCheckpoint { lane: usize, pos: u64 },
    /// Restore a lane's saved prompt-end recurrent/conv state at `pos` across all stages.
    RestoreLaneCheckpoint { lane: usize, pos: u64 },
    /// Tells every card that a request begins or ends on a lane.
    LaneNote { lane: usize, note: LaneNote },
    /// Encode one or more whole images on a single card worker's replicated vision tower.
    EncodeImages { images: Vec<PreparedImage> },
    /// Stage soft-token BF16 embeddings onto rank 0 for `[IMG]` override during prompt tiles.
    StageSoftEmbeddings {
        lane: usize,
        positions: Vec<u64>,
        hidden_bf16: Vec<u16>,
    },
}

/// Result returned to the scheduler once stage `N - 1` completes a [`Microbatch`].
#[derive(Debug)]
struct StageCompleted {
    stage_count: usize,
    item: Microbatch,
    output_tokens: Vec<i32>,
    output_token: Option<i32>,
    logits_f32: Vec<f32>,
    lists: Vec<u8>,
    stage_compute_us: Vec<f64>,
    hops: Vec<HopTiming>,
    /// Wall clock when this microbatch (or the preceding `MtpDraft` cycle) started, used to feed
    /// the shared [`LanePace`] rule on completion.
    started_at: Instant,
}

/// Active request occupying one scheduler lane (`0..max_lanes`).
struct ActiveLane {
    host_report: Option<TierReport>,
    job: LaneJob,
    exclusive: bool,
    started_at: Instant,
    first_token_at: Option<Instant>,
    /// Next prompt index to inject into stage 0.
    prompt_injected: usize,
    /// Stages that acknowledged this request before retirement.
    observers: observations::Started,
    /// Prompt tokens fully committed at stage `N - 1`.
    prompt_committed: usize,
    /// Prefix tokens reused from this lane's prior state without re-prefill.
    reused_tokens: usize,
    /// Longest common prefix length against held lanes at admission time.
    prefix_lcp: usize,
    /// Number of tiles/steps for this lane currently traveling through stages `0..N`.
    in_flight: usize,
    /// Keep a draining packed group together until its original requests leave.
    grouped: waves::LaneSet,
    /// True while a local card `N - 1` `MtpDraft` request is in flight for this lane.
    draft_in_flight: bool,
    /// Wall clock when the in-flight `MtpDraft` started so `LanePace` measures full draft+verify.
    draft_started_at: Option<Instant>,
    /// A finished step whose next token needs a whole row, and what its lists decided.
    unread: Option<(StageCompleted, PickedSoFar)>,
    /// Draft tokens returned by card `N - 1` `MtpDraft`, ready for the next `Decode` injection.
    pending_drafts: Option<Vec<i32>>,
    /// Current committed sequence position (`prompt_committed + fed_decode_tokens`).
    committed_pos: u64,
    /// Tokens fed into and committed in this lane's card state (`len == committed_pos`).
    committed_tokens: Vec<i32>,
    /// Last emitted token (anchor for the next decode step).
    last_token: Option<i32>,
    /// Full token history (`prompt ++ emitted_tokens`) for MTP priming & `SuffixLookup`.
    history: Vec<i32>,
    /// Number of shifted tokens in `history[1..]` already committed into MTP KV cache on card `N - 1`.
    mtp_primed_until: usize,
    /// Per-lane lossless host suffix matcher (`SuffixLookup`).
    lookup: SuffixLookup,
    /// Stays set across deferred score reads until this step completes.
    lookup_step: bool,
    /// Shared per-lane decode launch reporter (`LaneSteps`).
    steps: LaneSteps,
    /// Tokens emitted so far (kept for `GenReport::generated_tokens`).
    emitted_tokens: Vec<i32>,
    /// Shared host sampler + penalties + grammar + logprobs picker when host pick is needed.
    picker: Option<Picker>,
    forks: Vec<ForkRecord>,
    lane_error: Option<String>,
    had_rollback: bool,
    launches: u64,
    drafted_total: u64,
    accepted_total: u64,
    cancelling: bool,
    finished: bool,
    /// Set once the cards were told that this request is over: how many answers it still waits for.
    end_told: Option<usize>,
    hit_eos: bool,
    /// Deferred rollback required before injecting the next decode step for this lane.
    pending_rollback: Option<u64>,
    /// Prompt tokens whose prompt-end recurrent/conv checkpoint is saved on every stage.
    saved_prompt_checkpoint: Option<Vec<i32>>,
    /// Strictly-shorter pre-end READ checkpoint position newly saved during this request's prefill.
    saved_pre_end_pos: Option<usize>,
    saved_boundary: Option<usize>,
    /// True once a pre-end READ checkpoint already covers the final 1–2 rows (either restored on
    /// admission or saved during this request), preventing double-splitting a 2-token tail.
    suppress_pre_end_split: bool,
    /// Content + post-resize grid digests of this request's images (stored alongside the READ
    /// prompt checkpoint so distinct equal-size images never collide in `PrefixTracker`).
    image_digests: Vec<[u64; 2]>,
    /// First `[IMG]` token position of each image in `image_digests` (empty for text-only jobs).
    image_start_positions: Vec<u64>,
    /// Vision timing report attached to `LaneDone` when this request carried images.
    vision_report: Option<VisionReport>,
}

impl ActiveLane {
    // TODO(proof #1217): cancellation is sticky until all submitted work for this lane drains.
    fn cancelled(&mut self) -> bool {
        self.cancelling = self.cancelling || self.job.cancel.load(Ordering::Relaxed);
        self.cancelling
    }

    fn finish_draft(&mut self, tokens: Vec<i32>) {
        self.draft_in_flight = false;
        self.mtp_primed_until = self.history.len().saturating_sub(1);
        if !self.cancelling && !self.finished {
            self.pending_drafts = Some(tokens);
        }
    }

    fn prompt_len(&self) -> usize {
        self.job.prompt.len()
    }

    fn max_tokens(&self) -> usize {
        usize::try_from(self.job.params.max_new).unwrap_or(usize::MAX)
    }

    fn want_logits(&self) -> bool {
        self.picker.is_some()
    }

    fn scores(&self, vocab: usize) -> Scores {
        match &self.picker {
            None => Scores::None,
            Some(_) if takes_lists(&self.job.params, vocab as u64) => Scores::Lists,
            Some(_) => Scores::Rows,
        }
    }

    fn spec_enabled(&self) -> bool {
        drafts_wanted(&self.job.params)
    }

    /// The request names the number of its drafts, so no pace decides whether they are made.
    fn fixed_drafts(&self) -> bool {
        let p = &self.job.params;
        p.spec_k.or(p.force_draft_k).is_some() || matches!(p.draft_tokens, DraftTokens::Fixed(_))
    }

    fn draft_capacity(&self, max_ctx: u64) -> usize {
        let remaining = self.max_tokens().saturating_sub(self.emitted_tokens.len());
        let pinned = self.job.params.spec_k.or(self.job.params.force_draft_k);
        draft_width_limit(remaining, self.committed_pos, max_ctx, pinned).min(self.job.params.draft_tokens.most())
    }

    pub(super) fn pending_verify_width(&self, cfg: &SchedulerConfig) -> usize {
        if !self.spec_enabled() || cfg.builtin_mtp_depth == 0 {
            return 0;
        }
        self.pending_drafts
            .as_ref()
            .map_or(0, |drafts| drafts.len().min(self.draft_capacity(cfg.max_ctx)))
    }

    pub(super) fn has_pending_verify_drafts(&self, cfg: &SchedulerConfig) -> bool {
        self.pending_verify_width(cfg) > 0
    }

    fn eos_tokens(&self, default_eos: Option<i32>) -> Vec<i32> {
        if !self.job.params.stop_on_eos {
            return Vec::new();
        }
        let mut out = self.job.params.extra_eos_ids.clone();
        if let Some(eos) = default_eos {
            if !out.contains(&eos) {
                out.push(eos);
            }
        }
        out
    }

    fn has_more_prompt_to_inject(&self) -> bool {
        !self.cancelling && !self.finished && self.prompt_injected < self.prompt_len()
    }

    fn ready_for_decode_inject(&self) -> bool {
        !self.cancelling
            && !self.finished
            && self.prompt_committed == self.prompt_len()
            && self.in_flight == 0
            && !self.draft_in_flight
            && self.pending_rollback.is_none()
            && self.last_token.is_some()
            && self.emitted_tokens.len() < self.max_tokens()
    }

    fn view(&self) -> LaneView {
        let state = if self.finished {
            "done"
        } else if self.prompt_committed < self.prompt_len() {
            "prefill"
        } else {
            "decode"
        };
        LaneView {
            state,
            job: Some(self.job.id),
            prompt_tokens: self.prompt_len() as u64,
            generated: self.emitted_tokens.len() as u64,
            reused: self.reused_tokens as u64,
            busy: true,
        }
    }
}

/// Tuning knobs for the multi-user pipeline scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_lanes: usize,
    pub max_ctx: u64,
    pub tile_rows: u32,
    /// Number of pipeline stages (`1` for single-card Nano, `4` for 4-card Flash).
    pub world_size: usize,
    /// When `true` (`GAUDIUM_NEMO_PREFILL_TILE=auto`), pick per-prompt tile width in
    /// `{1024, 2048, 4096}` capped at `tile_rows` based on unread prompt length and `world_size`.
    pub adaptive_tile: bool,
    /// The settings of wide tiles: on several cards the width can follow the length of the prompt,
    /// and with one context length resident at a time `adaptive_tile` also uses 2,048 and 4,096 rows.
    pub(crate) tiles: TileOptions,
    /// Maximum steps, and maximum prompt tiles, inside the `N`-stage pipeline at a time.
    /// Default = `world_size` (one per card stage, keeping all `N` cards busy).
    pub max_in_flight: usize,
    /// When `> 0`, run built-in `depth`-deep MTP locally on card `N - 1` (`WorkerCmd::MtpDraft`,
    /// zero inter-card hops). When `0`, use the host-side `drafter: &mut dyn NemoDrafter`.
    pub builtin_mtp_depth: usize,
    /// When `> 0`, check shared lossless `SuffixLookup` before neural MTP drafting.
    pub prompt_lookup_max: usize,
    /// Primary model EOS token ID (merged with `GenParams::extra_eos_ids` when `stop_on_eos`).
    pub eos_id: Option<i32>,
    /// Vocabulary size expected for host-picked logit rows (`0` infers from payload length).
    pub vocab_size: usize,
    /// Reuse a free lane's held GDP + Sparse MQA state when a follow-up prompt strictly extends it.
    pub enable_prefix_reuse: bool,
    /// When `true` (default), allow the shared [`LanePace`] rule to pause unpinned drafting when
    /// measured drafted cycles are slower than `K = 0`.
    pub adaptive_depth: bool,
    /// When `true` (`GAUDIUM_NEMO_PREFILL_BUCKETS=1`), decompose non-`tile_rows` prompt tails into
    /// canonical reusable cached buckets (`[512, 256, 128, 64, 32, 16, 4, 1]`).
    pub prefill_buckets: bool,
    /// Lets the drafted steps of different users in one last-card cycle apart ([`EntryPace`]).
    /// The cards take the other half of the switch from the same variable (`LaneSpread`).
    pub spread_lanes: bool,
    /// Publish only target rows selected by verification, once on every stage.
    pub committed_observations: bool,
    /// Stage owning the selected radar KV cache or the first hidden reader.
    pub reader_rank: Option<usize>,
    /// The single lane reads live keys and can sum them before verification.
    pub prefill_keys: bool,
    /// A file capture is explicitly requested for every generation.
    pub capture: bool,
    pub packed_step: bool,
    pub wave_pack: bool,
    pub prefill_interleave: bool,
    /// Present an all-ready initial cohort independent of mock worker thread timing.
    #[cfg(test)]
    pub synchronize_first_decode: bool,
    pub batched_draft: bool,
    pub fair_prefill: bool,
    pub mask_tail: bool,
    pub prefix_checkpoints: bool,
}

impl SchedulerConfig {
    fn observes(&self, lane: &ActiveLane) -> bool {
        self.committed_observations && (self.capture || self.reader_rank.is_none() || lane.job.params.insight.is_some())
    }

    pub fn for_cluster(max_lanes: usize, max_ctx: u64, tile_rows: u32, world_size: usize) -> Self {
        Self {
            max_lanes,
            max_ctx,
            tile_rows,
            world_size: world_size.max(1),
            adaptive_tile: false,
            tiles: TileOptions::default(),
            max_in_flight: world_size.max(1),
            builtin_mtp_depth: 0,
            prompt_lookup_max: 0,
            eos_id: None,
            vocab_size: 0,
            enable_prefix_reuse: true,
            adaptive_depth: true,
            prefill_buckets: false,
            spread_lanes: false,
            committed_observations: false,
            reader_rank: None,
            prefill_keys: false,
            capture: false,
            packed_step: false,
            wave_pack: false,
            prefill_interleave: false,
            #[cfg(test)]
            synchronize_first_decode: false,
            batched_draft: false,
            fair_prefill: false,
            mask_tail: false,
            prefix_checkpoints: false,
        }
    }

    /// The width of the full tiles of a prompt of `length` tokens, `reused` of them already read.
    // TODO(proof #1217): never wider than the tiles the cards were opened with.
    pub(crate) fn rows_per_tile(&self, length: usize, reused: usize) -> u32 {
        let left = length.saturating_sub(reused);
        if self.tiles.short_tile.is_some() {
            self.tiles.prompt_width(left, self.tile_rows, self.world_size)
        } else if self.adaptive_tile {
            let rows = super::engine::adaptive_prompt_tile_rows_with_pool_pin(
                left,
                self.tile_rows,
                self.world_size,
                self.tiles.pool_pin,
            );
            self.tiles.resident_width(rows, self.tile_rows)
        } else {
            prompt_width(self.world_size, length, self.tile_rows as usize) as u32
        }
    }

    pub const fn with_adaptive_tile(mut self, enabled: bool) -> Self {
        self.adaptive_tile = enabled;
        self
    }

    pub const fn with_lane_spread(mut self, on: bool) -> Self {
        self.spread_lanes = on;
        self
    }

    pub(crate) const fn with_tiles(mut self, tiles: TileOptions) -> Self {
        self.tiles = tiles;
        self
    }

    pub const fn with_builtin_mtp(mut self, depth: usize, prompt_lookup_max: usize) -> Self {
        self.builtin_mtp_depth = depth;
        self.prompt_lookup_max = prompt_lookup_max;
        self
    }

    pub const fn with_adaptive_depth(mut self, enabled: bool) -> Self {
        self.adaptive_depth = enabled;
        self
    }

    pub const fn with_prefill_buckets(mut self, enabled: bool) -> Self {
        self.prefill_buckets = enabled;
        self
    }
}

/// Aggregate telemetry returned when a scheduled batch completes.
#[derive(Clone, Debug, Default)]
pub struct ScheduleStats {
    pub total_microbatches: u64,
    pub total_tiles: u64,
    pub total_decode_steps: u64,
    /// Peak concurrent microbatches simultaneously inside the `N`-stage pipeline.
    pub peak_pipeline_depth: usize,
    /// Peak physical decode commands and participating lanes under wave packing.
    pub peak_wave_depth: usize,
    pub peak_decode_lanes: usize,
    pub total_hops: u64,
    pub picks: PickStats,
    /// Times the scheduler waited for a drafted step's turn to enter ([`EntryPace`]).
    pub paced_waits: u64,
    pub lookup_attempts: u64,
    pub lookup_hits: u64,
    pub lookup_accepted_tokens: u64,
    /// Successful mixed-depth worker commands, before backend head and chunk splitting.
    pub mixed_depth_draft_batches: u64,
}

impl ScheduleStats {
    pub fn lookup_hit_rate(&self) -> f64 {
        self.lookup_hits as f64 / self.lookup_attempts.max(1) as f64
    }

    pub fn mean_lookup_accepted_tokens(&self) -> f64 {
        self.lookup_accepted_tokens as f64 / self.lookup_hits.max(1) as f64
    }
}

/// How the steps whose tokens the host picks got their scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PickStats {
    /// Steps and rows that came as lists of their best scores.
    pub listed_steps: u64,
    pub listed_rows: u64,
    /// Steps a list did not decide, and the rows then read whole.
    pub undecided_steps: u64,
    pub read_rows: u64,
    /// Rows that came whole at once, because lists cannot serve the request.
    pub whole_rows: u64,
}

impl std::fmt::Display for PickStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { listed_steps, listed_rows, undecided_steps, read_rows, whole_rows } = self;
        write!(f, "lists: {listed_steps} steps / {listed_rows} rows, undecided: {undecided_steps} steps / {read_rows} rows read, whole: {whole_rows} rows")
    }
}

/// Where the scheduler's thread waited for the cards, for `GAUDIUM_NEMO_PROFILE=1`: the time it
/// was blocked on a reply while a step, a draft or anything else (a tile) was out, since the last
/// request ended. Against the stages' own step and draft times this splits the time between steps
/// into the scheduler's work and the way to the worker and back. Off, it reads no clock.
struct WaitSplit {
    on: bool,
    /// Blocked with a step out, with a draft out, with anything else out, and waits that ended
    /// with no reply (a drafted step held back for its turn).
    blocked: [std::time::Duration; 4],
    count: [u32; 4],
}

impl WaitSplit {
    fn from_env() -> Self {
        let on = std::env::var("GAUDIUM_NEMO_PROFILE").is_ok_and(|v| v == "1");
        Self { on, blocked: Default::default(), count: [0; 4] }
    }

    fn start(&self) -> Option<Instant> {
        self.on.then(Instant::now)
    }

    fn end(&mut self, started: Option<Instant>, phase: Phase) {
        self.add(started, match phase {
            Phase::Verify => 0,
            Phase::Draft => 1,
            _ => 2,
        });
    }

    fn add(&mut self, started: Option<Instant>, part: usize) {
        if let Some(started) = started {
            self.blocked[part] += started.elapsed();
            self.count[part] += 1;
        }
    }

    fn report(&mut self, lane: usize, total_ms: f64, ttft_ms: f64) {
        if !self.on {
            return;
        }
        let [step, draft, other, held] = [0, 1, 2, 3].map(|i| (self.count[i], self.blocked[i].as_secs_f64() * 1e3));
        crate::log_behind!(
            "[PROFILE wait] lane={lane} total={total_ms:.2}ms first_token={ttft_ms:.2}ms | blocked on steps={:.2}ms ({}) drafts={:.2}ms ({}) other={:.2}ms ({}) held={:.2}ms ({})",
            step.1, step.0, draft.1, draft.0, other.1, other.0, held.1, held.0,
        );
        (self.blocked, self.count) = (Default::default(), [0; 4]);
    }
}

/// Static [`LaneFeed`] wrapper so [`serve_pipelined`] and [`serve_lane_feed`] share ONE scheduler.
pub(super) struct StaticFeed {
    pub(super) jobs: VecDeque<LaneJob>,
}

impl LaneFeed for StaticFeed {
    fn head(&mut self, idle: bool) -> FeedHead {
        match self.jobs.front() {
            Some(j) => FeedHead::Job { exclusive: j.exclusive(false) },
            None if idle => FeedHead::End,
            None => FeedHead::Empty,
        }
    }
    fn take(&mut self) -> Option<LaneJob> {
        self.jobs.pop_front()
    }
    fn lanes(&mut self, _view: &[LaneView]) {}
}

/// What the picks of a step came to so far. Row `committed.len()` comes next.
#[derive(Clone, Debug, Default)]
struct PickedSoFar {
    committed: Vec<i32>,
    accepted: usize,
    hit_eos: bool,
}

/// The scores of a step's rows.
enum StepRows<'a> {
    Fp32(&'a [f32]),
    /// The list of each row's best scores.
    Lists(&'a [u8]),
    /// The BF16 rows from this one on.
    Bf16(usize, &'a [u16]),
}

/// Verifies a decode or speculative-verify step using Gaudium's shared [`Picker`].
/// Stops immediately on the first draft mismatch so penalty, grammar, logprob, and seeded RNG
/// states advance identically to `K = 0` token for token. `None`: a list does not decide the next
/// row's token. The same call with that row's scores goes on from there.
fn verify_host_picked_step(
    active: &mut ActiveLane,
    start_pos: u64,
    drafts: &[i32],
    scores: StepRows<'_>,
    vocab: usize,
    eos: &[i32],
    rem: usize,
    so_far: &mut PickedSoFar,
) -> Result<Option<VerifyOutcome>, String> {
    let expected_rows = 1 + drafts.len();
    let (first, whole) = match scores {
        StepRows::Fp32(v) => (0, vocab > 0 && v.len() == expected_rows * vocab),
        StepRows::Lists(v) => (0, vocab > 0 && v.len() as u64 == expected_rows as u64 * direct_row_list::LIST_BYTES),
        StepRows::Bf16(first, v) => {
            (first, vocab > 0 && first <= expected_rows && v.len() == (expected_rows - first) * vocab)
        }
    };
    if !whole || so_far.committed.len() < first {
        return Err(format!("host-picked verify: scores do not hold {expected_rows} rows of {vocab}"));
    }
    let prompt_len = active.prompt_len();
    let picker = active
        .picker
        .as_mut()
        .ok_or_else(|| "internal: missing host picker for verify step".to_string())?;
    for r in so_far.committed.len()..expected_rows.min(rem) {
        let noise = u32::try_from(start_pos + r as u64)
            .map_err(|_| "sampler position overflow".to_string())?;
        let pos = noise
            .checked_add(1)
            .ok_or_else(|| "output position overflow".to_string())?;
        let at = (r - first) * vocab..(r - first + 1) * vocab;
        let tok = match scores {
            StepRows::Fp32(v) => picker.pick_checked_row_f32(
                &active.job.params,
                &v[at],
                prompt_len,
                pos,
                noise,
                &mut active.forks,
            )?,
            StepRows::Bf16(_, v) => {
                let mut row = v[at].to_vec();
                picker.pick_checked_row(
                    &active.job.params,
                    &mut row,
                    prompt_len,
                    pos,
                    noise,
                    &mut active.forks,
                )?
            }
            StepRows::Lists(v) => {
                let list = direct_row_list::of_row(v, r)?;
                match picker.pick_listed(&active.job.params, list, vocab, pos, noise)? {
                    None => return Ok(None),
                    Some(tok) => {
                        if so_far.take(tok, drafts.get(r), eos) {
                            break;
                        }
                        continue;
                    }
                }
            }
        };
        if so_far.take(tok, drafts.get(r), eos) {
            break;
        }
    }
    let drafted = drafts.len();
    let PickedSoFar { committed, accepted, hit_eos } = std::mem::take(so_far);
    let new_pos = start_pos + 1 + accepted as u64;
    let needs_rollback = drafted > 0 && accepted < drafted;
    Ok(Some(VerifyOutcome {
        drafted,
        accepted,
        committed,
        new_pos,
        needs_rollback,
        hit_eos,
    }))
}

impl PickedSoFar {
    /// Adds the token of the next row, and says whether the step ends with it.
    fn take(&mut self, tok: i32, draft: Option<&i32>, eos: &[i32]) -> bool {
        self.committed.push(tok);
        self.hit_eos = eos.contains(&tok);
        if self.hit_eos {
            return true;
        }
        let same = draft == Some(&tok);
        self.accepted += usize::from(same);
        !same
    }
}

fn publish_lane_views(
    lanes: &[Option<ActiveLane>],
    feed: &mut dyn LaneFeed,
    last: &mut Vec<LaneView>,
) {
    let views: Vec<LaneView> = lanes
        .iter()
        .map(|slot| {
            slot.as_ref().map_or_else(
                || LaneView { state: "free", ..LaneView::default() },
                ActiveLane::view,
            )
        })
        .collect();
    if views != *last {
        feed.lanes(&views);
        *last = views;
    }
}

/// Core multi-user overlapping pipeline scheduler over `N >= 1` card workers, driven directly by
/// any [`LaneFeed`] and maintaining per-lane [`PrefixTracker`] reuse state and shared [`LanePace`]
/// draft pacing across turns.
///
/// Safety: if ANY worker errors, its pump immediately aborts all inter-card rings so every
/// sibling stage wakes up, all pump threads join, and `cluster.close_all()` drains and closes
/// every card cleanly.
pub fn serve_lane_feed_with_prefix(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    feed: &mut dyn LaneFeed,
    prefix: &mut PrefixTracker,
) -> Result<ScheduleStats, String> {
    let mut pace = LanePace::new(cfg.max_lanes);
    serve_lane_feed_with_prefix_and_pace(cluster, drafter, cfg, feed, prefix, &mut pace)
}

/// The report of a request that was cancelled before its lane took it: nothing read or written.
fn cancelled_before_start(job: &LaneJob) -> GenReport {
    GenReport { prompt_tokens: job.prompt.len(), stopped_by_cancel: true, ..GenReport::default() }
}

/// Like [`serve_lane_feed_with_prefix`], persisting the shared [`LanePace`] state across requests.
pub(crate) fn serve_lane_feed_with_prefix_and_pace(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    feed: &mut dyn LaneFeed,
    prefix: &mut PrefixTracker,
    pace: &mut LanePace,
) -> Result<ScheduleStats, String> {
    serve_lane_feed_with_vision(cluster, drafter, cfg, feed, prefix, pace, None)
}

/// Core multi-user overlapping pipeline scheduler with optional on-card vision encoding (single
/// image on rank 0 with 0 gather; multi-image parallel 1-image-per-card across ranks `0..W`),
/// shared `KeptImages` reuse, READ-only cap-2 prompt checkpoints, and shared [`LanePace`] pacing.
pub(crate) fn serve_lane_feed_with_vision(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    feed: &mut dyn LaneFeed,
    prefix: &mut PrefixTracker,
    pace: &mut LanePace,
    mut vision: Option<VisionRuntime<'_>>,
) -> Result<ScheduleStats, String> {
    if !cluster.is_healthy() {
        return Err("NemoChonk scheduler: CardCluster is not healthy".into());
    }
    if let Err(err) = cluster.check_peers() {
        return cluster.fail_and_close(err);
    }
    if cfg.max_lanes == 0 || cfg.tile_rows == 0 || cfg.max_ctx == 0 {
        return Err("NemoChonk scheduler: invalid zero max_lanes/tile_rows/max_ctx".into());
    }

    // TODO(proof #1217): every lane index is inside the planned capacity on every worker.
    if cluster.members.iter().any(|m| cfg.max_lanes > m.spec.lanes) {
        return Err(format!("NemoChonk scheduler: {} lanes exceed the admitted worker capacity", cfg.max_lanes));
    }

    #[cfg(test)]
    let step_clock = tests::step_clock;
    #[cfg(not(test))]
    let step_clock = Instant::now;

    let n_stages = cluster.world_size();
    let interleave = cfg.prefill_interleave && cfg.max_lanes > 1;
    let wave_pack = interleave || (cfg.wave_pack && n_stages > 1);
    let max_in_flight = cfg.max_in_flight.max(1);
    // TODO(proof #1217): when tiles and steps can overtake each other, each
    // kind must fit its ring. Otherwise a send can block the tile its receiver awaits.
    let mixed_limit = cluster.members.iter().map(|m| m.spec.ring_slots.max(1))
        .fold(max_in_flight, usize::min);
    let fair_prefill = interleave || (cfg.fair_prefill && cfg.max_lanes > 1);
    let packed = cfg.packed_step && cfg.max_lanes > 1;
    let batched = cfg.batched_draft && cfg.max_lanes > 1;
    let row_limit = cluster.members.iter().map(|m| m.spec.max_step_rows)
        .fold(PACKED_MAX_ROWS, u32::min) as usize;
    // The anchor must fit even without lookup, so the packing limit is nonzero.
    super::engine::validate_lookup_rows(cfg.prompt_lookup_max, row_limit as u32)?;
    let steady_rows_per_lane = 1usize
        .saturating_add(cfg.builtin_mtp_depth.max(drafter.kind().max_draft_k()));
    let packed_cap = (row_limit / steady_rows_per_lane).clamp(1, row_limit);
    let lookup_min = (cfg.builtin_mtp_depth > 0 && cfg.prompt_lookup_max > 0)
        .then(prompt_lookup_min).flatten();
    let lookup_vocab = match cfg.vocab_size {
        0 => i32::MAX,
        size => i32::try_from(size).unwrap_or(i32::MAX),
    };
    let mut stats = ScheduleStats::default();
    let mut waits = WaitSplit::from_env();
    let counters = prefix.host.as_ref().map(|h| &h.persistence).or(prefix.monitor.as_ref()).cloned();
    let mut published = (0, 0, 0, 0, 0, 0);
    let mut lanes: Vec<Option<ActiveLane>> = (0..cfg.max_lanes).map(|_| None).collect();
    let mut last_views = Vec::<LaneView>::new();

    // Per-stage command channels into N stage pump threads so every card works concurrently.
    let mut stage_txs = Vec::with_capacity(n_stages);
    let mut stage_rxs = Vec::with_capacity(n_stages);
    for _ in 0..n_stages {
        let (tx, rx) = mpsc::channel::<Microbatch>();
        stage_txs.push(tx);
        stage_rxs.push(rx);
    }
    let (done_tx, done_rx) = mpsc::channel::<Result<(usize, WorkerReply, Microbatch), String>>();
    let rings = &cluster.rings;
    let live = &*cluster.live;

    let run_res: Result<(), String> = crate::threads::scope_result(|scope| {
        let mut pump_handles = Vec::with_capacity(n_stages);
        for (rank, (m, rx)) in cluster.members.iter_mut().zip(stage_rxs).enumerate() {
            let sock = &m.sock;
            let peer = m.handle.peer();
            let pci = m.spec.pci.canonical();
            let done_tx = done_tx.clone();
            pump_handles.push(scope.spawn(move || {
                let to_cmd = |item: &Microbatch| -> WorkerCmd {
                    match item {
                        Microbatch::Host { cmd, .. } => (**cmd).clone(),
                        Microbatch::Tile {
                            step_seq,
                            lane,
                            start_pos,
                            active_rows,
                            tile_rows,
                            tokens,
                            mtp_prime_tokens,
                            want_logits,
                            ..
                        } => WorkerCmd::RunTile {
                            step_seq: *step_seq,
                            input_tokens: if n_stages == 1 {
                                if !mtp_prime_tokens.is_empty() {
                                    mtp_prime_tokens.clone()
                                } else {
                                    tokens.clone()
                                }
                            } else if rank == 0 {
                                tokens.clone()
                            } else if rank + 1 == n_stages {
                                mtp_prime_tokens.clone()
                            } else {
                                Vec::new()
                            },
                            tile: TileArgs {
                                lane: *lane,
                                start_pos: *start_pos,
                                active_rows: *active_rows,
                                tile_rows: *tile_rows,
                            },
                            want_logits: *want_logits,
                        },
                        Microbatch::Decode { .. } => batching::step_cmd(std::slice::from_ref(item), rank),
                        Microbatch::Packed(steps) => batching::step_cmd(steps, rank),
                        Microbatch::ReadScores { step_seq, lane, first, rows } => {
                            WorkerCmd::ReadScores { step_seq: *step_seq, lane: *lane, first: *first, rows: *rows }
                        }
                        Microbatch::MtpDraft { step_seq, request } => WorkerCmd::MtpDraft {
                            step_seq: *step_seq, request: request.clone(),
                        },
                        Microbatch::DraftBatch { step_seq, requests } => WorkerCmd::MtpDraftBatch {
                            step_seq: *step_seq, requests: batching::wire_requests(requests),
                        },
                        Microbatch::ResetLane { lane } => WorkerCmd::ResetLane { lane: *lane },
                        Microbatch::RollbackLane { lane, accepted_pos } => {
                            WorkerCmd::RollbackLane { lane: *lane, accepted_pos: *accepted_pos }
                        }
                        Microbatch::SaveLaneCheckpoint { lane, pos } => {
                            WorkerCmd::SaveLaneCheckpoint { lane: *lane, pos: *pos }
                        }
                        Microbatch::RestoreLaneCheckpoint { lane, pos } => {
                            WorkerCmd::RestoreLaneCheckpoint { lane: *lane, pos: *pos }
                        }
                        Microbatch::LaneNote { lane, note } => {
                            WorkerCmd::LaneNote { lane: *lane, note: *note }
                        }
                        Microbatch::EncodeImages { images } => {
                            WorkerCmd::EncodeImages { images: images.clone() }
                        }
                        Microbatch::StageSoftEmbeddings { lane, positions, hidden_bf16 } => {
                            WorkerCmd::StageSoftEmbeddings {
                                lane: *lane,
                                positions: positions.clone(),
                                hidden_bf16: hidden_bf16.clone(),
                            }
                        }
                    }
                };
                pump_card_peer(
                    sock,
                    peer,
                    (live, rank),
                    rx,
                    to_cmd,
                    |rep, item| match item {
                        Microbatch::Host { reply, .. } => reply.send(rep).is_ok(),
                        item => done_tx.send(Ok((rank, rep, item))).is_ok(),
                    },
                    |e| {
                        for r in rings {
                            r.abort();
                        }
                        let _ = done_tx.send(Err(format!("card {rank} [{pci}] {e}")));
                    },
                );
            }));
        }
        drop(done_tx);

        // Scheduler event loop state.
        let mut trace = crate::engine::multi_card::step_trace::Trace::open("scheduler", 0, cfg.max_lanes == 1);
        let mut next_seq = 1u64;
        let mut in_flight_total = 0usize;
        let mut tiles_in_flight = 0usize;
        let mut decode_waves_in_flight = waves::Waves::default();
        let mut turns = waves::Interleave::default();
        // Pending per-stage replies keyed by sequence number (tracks when ALL N stages complete a microbatch).
        let mut pending_compute: BTreeMap<u64, StageCompleted> = BTreeMap::new();
        let mut pending_control_acks = 0usize;
        let mut pending_vision_job: Option<(LaneJob, bool)> = None;
        let mut followers = host::Followers::default();
        let mut next_decode_rr = 0usize;
        let mut next_tile_rr = 0usize;
        // A disk capture borrows an idle lane only until its next admission.
        let mut captures: Vec<VecDeque<host::Capture>> = (0..cfg.max_lanes).map(|_| VecDeque::new()).collect();
        // How far apart the drafted steps of different users enter, and the clock it counts on.
        let mut entry_pace = (cfg.spread_lanes || (wave_pack && cfg.max_lanes > 1)).then(EntryPace::default);
        let pace_t0 = Instant::now();
        let pace_now = || pace_t0.elapsed().as_micros() as u64;
        let broadcast_all = |item: Microbatch, stage_txs: &[mpsc::Sender<Microbatch>]| -> Result<(), String> {
            for tx in stage_txs {
                tx.send(item.clone())
                    .map_err(|_| "pipeline stage pump exited unexpectedly".to_string())?;
            }
            Ok(())
        };

        let fail_job = |job: &mut LaneJob, msg: String| {
            (job.out)(LaneOut::Done(Box::new(LaneDone {
                report: Err(msg),
                vision: None,
                prefix: None,
                host_tier: None,
            })));
        };
        let mut fatal: Option<String> = None;

        'main: loop {
            // Each feed starts its counters at zero. Publish changes to this load alone,
            // including while a persistent feed is still serving other requests.
            if let Some(counters) = &counters {
                let now = (stats.lookup_attempts, stats.lookup_hits, stats.lookup_accepted_tokens,
                    stats.mixed_depth_draft_batches, stats.peak_wave_depth, stats.peak_decode_lanes);
                if now != published {
                    let mut m = counters.lock().unwrap_or_else(|e| e.into_inner());
                    m.lookup_attempts += now.0 - published.0;
                    m.lookup_hits += now.1 - published.1;
                    m.lookup_accepted_tokens += now.2 - published.2;
                    m.mixed_depth_draft_batches += now.3 - published.3;
                    m.peak_wave_depth = m.peak_wave_depth.max(now.4);
                    m.peak_decode_lanes = m.peak_decode_lanes.max(now.5);
                    published = now;
                }
            }
            // TODO(proof #1217): barriers count every lane, including deferred score reads that no longer occupy a wave.
            if wave_pack {
                debug_assert_eq!(in_flight_total, lanes.iter().flatten().map(|a| a.in_flight).sum::<usize>());
                debug_assert_eq!(in_flight_total, tiles_in_flight + decode_waves_in_flight.lanes()
                    + lanes.iter().flatten().filter(|a| a.unread.is_some()).count());
            }
            // TODO(proof #1217): at most one frame per retiring lane between scheduling turns.
            let mut captured = false;
            for (lane, slot) in captures.iter_mut().enumerate() {
                if !slot.is_empty() {
                    let mut link = host::Link::new(&stage_txs, &mut next_seq, lane);
                    match host::Capture::advance(slot, &mut link) {
                        Ok(progress) => captured |= progress,
                        Err(e) => {
                            fatal = Some(e);
                            break 'main;
                        }
                    }
                }
            }
            if let Err(e) = followers.release(&mut lanes, prefix, &stage_txs, &mut next_seq) {
                fatal = Some(e);
                break 'main;
            }
            // 1. Dynamically admit waiting jobs from `feed` into free lanes.
            loop {
                let any_active = lanes.iter().any(Option::is_some);
                let any_draft_in_flight = lanes.iter().flatten().any(|a| a.draft_in_flight);
                let any_exclusive = lanes.iter().flatten().any(|a| a.exclusive);
                let has_free = lanes.iter().any(Option::is_none);
                if !has_free || any_exclusive || pending_vision_job.is_some() || followers.full(&lanes) {
                    break;
                }
                let idle = !any_active && captures.iter().all(VecDeque::is_empty)
                    && in_flight_total == 0
                    && !any_draft_in_flight
                    && pending_control_acks == 0;
                let follower = followers.take();
                let head = if follower.is_some() { FeedHead::Job { exclusive: false } } else { feed.head(idle) };
                match head {
                    FeedHead::End => {
                        if idle {
                            break 'main;
                        }
                        break;
                    }
                    FeedHead::Empty => {
                        if idle {
                            std::thread::yield_now();
                            continue 'main;
                        }
                        break;
                    }
                    FeedHead::Job { exclusive } => {
                        if exclusive && (any_active || in_flight_total > 0 || any_draft_in_flight) {
                            break;
                        }
                        let waiting_since = follower.as_ref().map(|(_, start)| *start);
                        let Some(mut job) = follower.map(|(job, _)| job).or_else(|| feed.take()) else {
                            continue;
                        };
                        if job.cancel.load(Ordering::Relaxed) {
                            let report = Ok(cancelled_before_start(&job));
                            (job.out)(LaneOut::Done(Box::new(LaneDone {
                                report,
                                vision: None,
                                prefix: None,
                                host_tier: None,
                            })));
                            continue;
                        }
                        if job.has_audio() {
                            (job.out)(LaneOut::Done(Box::new(LaneDone {
                                report: Err("NemoChonk Direct does not support audio inputs".into()),
                                vision: None,
                                prefix: None,
                                host_tier: None,
                            })));
                            continue;
                        }
                        if job.prompt.is_empty() || job.prompt.len() as u64 >= cfg.max_ctx {
                            let plen = job.prompt.len();
                            (job.out)(LaneOut::Done(Box::new(LaneDone {
                                report: Err(format!(
                                    "prompt of {plen} tokens leaves no room to reply in context {}",
                                    cfg.max_ctx
                                )),
                                vision: None,
                                prefix: None,
                                host_tier: None,
                            })));
                            continue;
                        }
                        // (a lookup may draft past the depth of the built-in drafter)
                        let own = drafter.kind().max_draft_k().max(cfg.builtin_mtp_depth);
                        let longest = own.max(longest_lookup(cfg.prompt_lookup_max, lookup_min));
                        if let Err(e) = job.params.draft_tokens.check(longest as u64) {
                            fail_job(&mut job, e);
                            continue;
                        }
                        if job.has_images() {
                            // Hold image jobs until any in-flight decoder microbatches drain so
                            // vision encoding runs cleanly on idle cards without interleaving.
                            pending_vision_job = Some((job, exclusive));
                            break;
                        }

                        let busy: Vec<bool> = lanes.iter().map(Option::is_some).collect();
                        let allow_reuse = cfg.enable_prefix_reuse && job.params.cache_prompt;
                        let Some((lane_idx, matched, lcp)) =
                            prefix.pick_free_lane(&busy, &job.prompt, allow_reuse)
                        else {
                            break;
                        };
                        let started_at = waiting_since.unwrap_or_else(Instant::now);
                        if fair_prefill && cfg.prefix_checkpoints && allow_reuse && waiting_since.is_none() {
                            if let Some((leader, row)) = host::Followers::leader(prefix, &lanes, &job, matched.reused()) {
                                followers.wait(leader, row, job, started_at);
                                continue;
                            }
                        }
                        // A live request takes precedence over an unfinished export of this lane.
                        captures[lane_idx].clear();
                        let link = host::Link::new(&stage_txs, &mut next_seq, lane_idx);
                        let (matched, mtp_gap, host_report) =
                            match prefix.resume(link, &cfg, &job, &[], matched) {
                                Ok(r) => r,
                                Err(e) => {
                                    fail_job(&mut job, e.clone());
                                    fatal = Some(e);
                                    break 'main;
                                }
                            };
                        let reused = matched.reused();
                        let lcp = lcp.max(reused);

                        prefix.record_admit(lane_idx, job.prompt.len(), matched, lcp);
                        let begin = LaneNote::Begin {
                            prompt: job.prompt.len() as u64,
                            cached: reused as u64,
                        };
                        if let Err(e) = broadcast_all(Microbatch::LaneNote { lane: lane_idx, note: begin }, &stage_txs) {
                            fatal = Some(e);
                            break 'main;
                        }
                        pending_control_acks += n_stages;
                        match matched {
                            PrefixMatch::None => {
                                if let Err(e) = drafter.reset_lane(lane_idx) {
                                    fatal = Some(e);
                                    break 'main;
                                }
                                let reset = Microbatch::ResetLane { lane: lane_idx };
                                if let Err(e) = broadcast_all(reset, &stage_txs) {
                                    fatal = Some(e);
                                    break 'main;
                                }
                                pending_control_acks += n_stages;
                            }
                            PrefixMatch::PromptCheckpoint { reused } => {
                                if let Err(e) = drafter.reset_lane(lane_idx) {
                                    fatal = Some(e);
                                    break 'main;
                                }
                                if host_report.is_none_or(|r| r.restore_bytes == 0) {
                                    let restore = Microbatch::RestoreLaneCheckpoint {
                                        lane: lane_idx,
                                        pos: reused as u64,
                                    };
                                    if let Err(e) = broadcast_all(restore, &stage_txs) {
                                        fatal = Some(e);
                                        break 'main;
                                    }
                                    pending_control_acks += n_stages;
                                }
                                if !mtp_gap.is_empty() {
                                    let prime = prime_mtp_gap(next_seq, lane_idx, reused, mtp_gap);
                                    next_seq += 1;
                                    if stage_txs[n_stages - 1].send(prime).is_err() {
                                        fatal = Some("last stage pump exited unexpectedly".into());
                                        break 'main;
                                    }
                                    pending_control_acks += 1;
                                }
                            }
                        }

                        let lookup = SuffixLookup::new_with_corpus(
                            &job.params.lookup_extra_tokens,
                            &job.prompt,
                        );
                        let history = job.prompt.clone();
                        let committed_tokens = job.prompt[..reused].to_vec();
                        let picker = needs_host_pick(&job.params)
                            .then(|| Picker::begin(&job.params, job.prompt.len()));
                        (job.out)(LaneOut::Started { lane: lane_idx, steps: true });
                        if reused > 0 {
                            (job.out)(LaneOut::PromptCached(reused as u64));
                        }
                        let req_spec_on =
                            drafts_wanted(&job.params);
                        let req_max_k = if cfg.builtin_mtp_depth > 0 {
                            cfg.builtin_mtp_depth.max(cfg.prompt_lookup_max)
                        } else {
                            drafter.kind().max_draft_k()
                        };
                        let pace_widths = [req_max_k.min(job.params.draft_tokens.most()) as u64];
                        pace.begins(
                            lane_idx,
                            if req_spec_on && req_max_k > 0 { &pace_widths } else { &[] },
                        );
                        lanes[lane_idx] = Some(ActiveLane {
                            job,
                            exclusive,
                            host_report,
                            started_at,
                            first_token_at: None,
                            prompt_injected: reused, observers: observations::Started::None,
                            prompt_committed: reused,
                            reused_tokens: reused,
                            prefix_lcp: lcp,
                            in_flight: 0,
                            draft_in_flight: false,
                            draft_started_at: None,
                            unread: None,
                            grouped: waves::LaneSet::default(),
                            pending_drafts: None,
                            committed_pos: reused as u64,
                            committed_tokens,
                            last_token: None,
                            history,
                            mtp_primed_until: reused,
                            lookup,
                            lookup_step: false,
                            steps: LaneSteps::default(),
                            emitted_tokens: Vec::new(),
                            picker,
                            forks: Vec::new(),
                            lane_error: None,
                            had_rollback: false,
                            launches: 0,
                            drafted_total: 0,
                            accepted_total: 0,
                            cancelling: false,
                            finished: false,
                            end_told: None,
                            hit_eos: false,
                            pending_rollback: None,
                            saved_prompt_checkpoint: None,
                            saved_pre_end_pos: None, saved_boundary: None,
                            suppress_pre_end_split: false,
                            image_digests: Vec::new(),
                            image_start_positions: Vec::new(),
                            vision_report: None,
                        });
                    }
                }
            }

            // 1b. Once the pipeline is quiescent, encode and admit any waiting vision job.
            if pending_vision_job.is_some()
                && in_flight_total == 0
                && !lanes.iter().flatten().any(|a| a.draft_in_flight)
                && pending_control_acks == 0
            {
                let (mut job, exclusive) = pending_vision_job.take().unwrap();
                if job.cancel.load(Ordering::Relaxed) {
                    let report = Ok(cancelled_before_start(&job));
                    (job.out)(LaneOut::Done(Box::new(LaneDone {
                        report,
                        vision: None,
                        prefix: None,
                        host_tier: None,
                    })));
                } else {
                    let imgs = job.images.take().unwrap_or_default();
                    let Some(vrt) = vision.as_mut() else {
                        fail_job(
                            &mut job,
                            "NemoChonk Direct load has no vision tower enabled (--vision-max-patches)"
                                .into(),
                        );
                        continue 'main;
                    };
                    if let Err(e) = vrt.limits.validate(Some(vrt.spec), &imgs) {
                        fail_job(&mut job, e);
                        continue 'main;
                    }
                    let all_positions = match pixtral_image_positions(&job.prompt, vrt.spec, &imgs) {
                        Ok(p) => p,
                        Err(e) => {
                            fail_job(&mut job, e);
                            continue 'main;
                        }
                    };
                    let img_digests = request_image_digests(&imgs);
                    let busy: Vec<bool> = lanes.iter().map(Option::is_some).collect();
                    let allow_reuse = cfg.enable_prefix_reuse && job.params.cache_prompt;
                    let Some((lane_idx, matched, lcp)) = prefix.pick_free_lane_with_images(
                        &busy,
                        &job.prompt,
                        &img_digests,
                        allow_reuse,
                    ) else {
                        fail_job(&mut job, "internal: no free lane for vision request".into());
                        continue 'main;
                    };
                    let started_at = Instant::now();
                    captures[lane_idx].clear();
                    let link = host::Link::new(&stage_txs, &mut next_seq, lane_idx);
                    let (matched, mtp_gap, host_report) =
                        match prefix.resume(link, &cfg, &job, &img_digests, matched) {
                            Ok(r) => r,
                            Err(e) => {
                                fail_job(&mut job, e.clone());
                                fatal = Some(e);
                                break 'main;
                            }
                        };
                    let reused = matched.reused();
                    let lcp = lcp.max(reused);

                    // Partition prompt `[IMG]` positions per image and skip encoding any image
                    // whose tokens lie completely inside the reused READ prefix.
                    let mut per_img_pos: Vec<&[u64]> = Vec::with_capacity(imgs.len());
                    let mut cursor = 0usize;
                    for im in &imgs {
                        let n = im.n_tokens();
                        per_img_pos.push(&all_positions[cursor..cursor + n]);
                        cursor += n;
                    }
                    let image_start_positions: Vec<u64> = per_img_pos
                        .iter()
                        .map(|ps| ps.first().copied().unwrap_or(u64::MAX))
                        .collect();
                    let mut prefix_reused_imgs = 0usize;
                    let mut needed_indices: Vec<usize> = Vec::new();
                    let mut needed_imgs: Vec<PreparedImage> = Vec::new();
                    for (i, im) in imgs.iter().enumerate() {
                        if per_img_pos[i].last().is_none_or(|&p| p < reused as u64) {
                            prefix_reused_imgs += 1;
                        } else {
                            needed_indices.push(i);
                            needed_imgs.push(im.clone());
                        }
                    }

                    // Encode only cache misses: single image or single card runs on rank 0 with
                    // zero gather; >=2 images on >=2 cards fan out 1 whole image per card across
                    // ranks `0..n_stages` in parallel with zero inter-layer exchange.
                    let decoder_dim = vrt.decoder_dim;
                    let mut stage_positions = Vec::<u64>::new();
                    let mut stage_hidden_bf16 = Vec::<u16>::new();
                    let mut encode_ms = 0.0f64;
                    let mut kept_reused_imgs = 0usize;
                    let mut embed_digests = Vec::<u64>::new();

                    if !needed_imgs.is_empty() {
                        let t_enc = Instant::now();
                        let mut ran_cards = false;
                        let enc_res = vrt.kept.rows::<String>(needed_imgs, |missing| {
                            ran_cards = true;
                            if n_stages == 1 || missing.len() == 1 {
                                let req_imgs: Vec<PreparedImage> =
                                    missing.iter().map(|&im| im.clone()).collect();
                                stage_txs[0]
                                    .send(Microbatch::EncodeImages { images: req_imgs })
                                    .map_err(|_| "rank 0 pump exited during EncodeImages".to_string())?;
                                match crate::threads::recv(&done_rx) {
                                    Ok(Ok((0, WorkerReply::ImagesEncoded { embeddings_bf16, .. }, _))) => {
                                        Ok(embeddings_bf16)
                                    }
                                    Ok(Ok((r, other, _))) => Err(format!(
                                        "unexpected reply from card {r} during EncodeImages: {other:?}"
                                    )),
                                    Ok(Err(e)) => Err(e),
                                    Err(_) => Err("stage pumps closed during EncodeImages".into()),
                                }
                            } else {
                                let mut buckets: Vec<Vec<PreparedImage>> = vec![Vec::new(); n_stages];
                                let mut placement: Vec<(usize, usize)> = Vec::with_capacity(missing.len());
                                for (i, &im) in missing.iter().enumerate() {
                                    let r = i % n_stages;
                                    let local = buckets[r].len();
                                    buckets[r].push(im.clone());
                                    placement.push((r, local));
                                }
                                let mut dispatched = 0usize;
                                for (r, bucket) in buckets.into_iter().enumerate() {
                                    if !bucket.is_empty() {
                                        stage_txs[r]
                                            .send(Microbatch::EncodeImages { images: bucket })
                                            .map_err(|_| {
                                                format!("card {r} pump exited during EncodeImages")
                                            })?;
                                        dispatched += 1;
                                    }
                                }
                                let mut per_rank: Vec<Option<Vec<Vec<u16>>>> = vec![None; n_stages];
                                for _ in 0..dispatched {
                                    match crate::threads::recv(&done_rx) {
                                        Ok(Ok((
                                            r,
                                            WorkerReply::ImagesEncoded { embeddings_bf16, .. },
                                            _,
                                        ))) => {
                                            per_rank[r] = Some(embeddings_bf16);
                                        }
                                        Ok(Ok((r, other, _))) => {
                                            return Err(format!(
                                                "unexpected reply from card {r} during parallel EncodeImages: {other:?}"
                                            ));
                                        }
                                        Ok(Err(e)) => return Err(e),
                                        Err(_) => {
                                            return Err(
                                                "stage pumps closed during parallel EncodeImages".into(),
                                            );
                                        }
                                    }
                                }
                                let mut ordered = Vec::with_capacity(missing.len());
                                for (r, local) in placement {
                                    let emb = per_rank[r]
                                        .as_mut()
                                        .and_then(|v| v.get_mut(local))
                                        .map(std::mem::take)
                                        .ok_or_else(|| {
                                            format!("missing encoded image {local} from card {r}")
                                        })?;
                                    ordered.push(emb);
                                }
                                Ok(ordered)
                            }
                        });
                        if ran_cards {
                            encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
                        }
                        match enc_res {
                            Ok((encoded_rows, reused_from_kept)) => {
                                kept_reused_imgs = reused_from_kept;
                                for (&orig_idx, (_, emb)) in
                                    needed_indices.iter().zip(encoded_rows.iter())
                                {
                                    let positions = per_img_pos[orig_idx];
                                    let expected = positions.len().saturating_mul(decoder_dim);
                                    if emb.len() != expected {
                                        fatal = Some(format!(
                                            "vision image {orig_idx}: embedding len {} != {} * {decoder_dim}",
                                            emb.len(),
                                            positions.len()
                                        ));
                                        break 'main;
                                    }
                                    embed_digests.push(bf16_slice_digest(emb));
                                    for (tok_i, &pos) in positions.iter().enumerate() {
                                        if pos >= reused as u64 {
                                            stage_positions.push(pos);
                                            stage_hidden_bf16.extend_from_slice(
                                                &emb[tok_i * decoder_dim..(tok_i + 1) * decoder_dim],
                                            );
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                fatal = Some(e);
                                break 'main;
                            }
                        }
                    }

                    let vision_report =
                        VisionReport::of(&imgs, prefix_reused_imgs + kept_reused_imgs, encode_ms);
                    crate::log_behind!(
                        "[nemochonk-vision] lane={lane_idx} match={matched:?} imgs={} prefix_reused={prefix_reused_imgs} kept_reused={kept_reused_imgs} tower_ms={encode_ms:.1} staged_rows={} embed_digests={embed_digests:016x?}",
                        imgs.len(),
                        stage_positions.len()
                    );

                    prefix.record_admit(lane_idx, job.prompt.len(), matched, lcp);
                    let begin = LaneNote::Begin {
                        prompt: job.prompt.len() as u64,
                        cached: reused as u64,
                    };
                    if let Err(e) = broadcast_all(Microbatch::LaneNote { lane: lane_idx, note: begin }, &stage_txs) {
                        fatal = Some(e);
                        break 'main;
                    }
                    pending_control_acks += n_stages;
                    match matched {
                        PrefixMatch::None => {
                            if let Err(e) = drafter.reset_lane(lane_idx) {
                                fatal = Some(e);
                                break 'main;
                            }
                            let reset = Microbatch::ResetLane { lane: lane_idx };
                            if let Err(e) = broadcast_all(reset, &stage_txs) {
                                fatal = Some(e);
                                break 'main;
                            }
                            pending_control_acks += n_stages;
                        }
                        PrefixMatch::PromptCheckpoint { reused } => {
                            if let Err(e) = drafter.reset_lane(lane_idx) {
                                fatal = Some(e);
                                break 'main;
                            }
                            if host_report.is_none_or(|r| r.restore_bytes == 0) {
                                let restore = Microbatch::RestoreLaneCheckpoint {
                                    lane: lane_idx,
                                    pos: reused as u64,
                                };
                                if let Err(e) = broadcast_all(restore, &stage_txs) {
                                    fatal = Some(e);
                                    break 'main;
                                }
                                pending_control_acks += n_stages;
                            }
                            if !mtp_gap.is_empty() {
                                let prime = prime_mtp_gap(next_seq, lane_idx, reused, mtp_gap);
                                next_seq += 1;
                                if stage_txs[n_stages - 1].send(prime).is_err() {
                                    fatal = Some("last stage pump exited unexpectedly".into());
                                    break 'main;
                                }
                                pending_control_acks += 1;
                            }
                        }
                    }

                    if !stage_positions.is_empty() {
                        if stage_txs[0]
                            .send(Microbatch::StageSoftEmbeddings {
                                lane: lane_idx,
                                positions: stage_positions,
                                hidden_bf16: stage_hidden_bf16,
                            })
                            .is_err()
                        {
                            fatal = Some("rank 0 pump exited during StageSoftEmbeddings".into());
                            break 'main;
                        }
                        pending_control_acks += 1;
                    }

                    let lookup =
                        SuffixLookup::new_with_corpus(&job.params.lookup_extra_tokens, &job.prompt);
                    let history = job.prompt.clone();
                    let committed_tokens = job.prompt[..reused].to_vec();
                    let picker = needs_host_pick(&job.params)
                        .then(|| Picker::begin(&job.params, job.prompt.len()));
                    (job.out)(LaneOut::Started { lane: lane_idx, steps: true });
                    if reused > 0 {
                        (job.out)(LaneOut::PromptCached(reused as u64));
                    }
                    let req_spec_on =
                        drafts_wanted(&job.params);
                    let req_max_k = if cfg.builtin_mtp_depth > 0 {
                        cfg.builtin_mtp_depth.max(cfg.prompt_lookup_max)
                    } else {
                        drafter.kind().max_draft_k()
                    };
                    let pace_widths = [req_max_k.min(job.params.draft_tokens.most()) as u64];
                    pace.begins(
                        lane_idx,
                        if req_spec_on && req_max_k > 0 { &pace_widths } else { &[] },
                    );
                    lanes[lane_idx] = Some(ActiveLane {
                        job,
                        exclusive,
                        host_report,
                        started_at,
                        first_token_at: None,
                        prompt_injected: reused, observers: observations::Started::None,
                        prompt_committed: reused,
                        reused_tokens: reused,
                        prefix_lcp: lcp,
                        in_flight: 0,
                        draft_in_flight: false,
                        draft_started_at: None,
                        unread: None,
                        grouped: waves::LaneSet::default(),
                        pending_drafts: None,
                        committed_pos: reused as u64,
                        committed_tokens,
                        last_token: None,
                        history,
                        mtp_primed_until: reused,
                        lookup,
                        lookup_step: false,
                        steps: LaneSteps::default(),
                        emitted_tokens: Vec::new(),
                        picker,
                        forks: Vec::new(),
                        lane_error: None,
                        had_rollback: false,
                        launches: 0,
                        drafted_total: 0,
                        accepted_total: 0,
                        cancelling: false,
                        finished: false,
                        end_told: None,
                        hit_eos: false,
                        pending_rollback: None,
                        saved_prompt_checkpoint: None,
                        saved_pre_end_pos: None, saved_boundary: None,
                        suppress_pre_end_split: false,
                        image_digests: img_digests,
                        image_start_positions,
                        vision_report: Some(vision_report),
                    });
                }
            }

            // 2. Check cancellations and retire any cancelled/finished lanes whose in_flight == 0.
            for lane_idx in 0..cfg.max_lanes {
                if let Some(active) = lanes[lane_idx].as_mut() {
                    active.cancelled();
                }
                let retire = lanes[lane_idx]
                    .as_ref()
                    .is_some_and(|a| (a.cancelling || a.finished) && a.in_flight == 0 && !a.draft_in_flight);
                // The cards hear of the end first. A request that ran alone waits for their last
                // counts: they have nothing else to do. Beside others it does not wait.
                if retire && lanes[lane_idx].as_ref().is_some_and(|a| a.end_told.is_none()) {
                    let alone = lanes.iter().flatten().count() == 1;
                    let a = lanes[lane_idx].as_mut().expect("the lane retires");
                    let outcome = match (&a.lane_error, a.cancelling) {
                        (Some(_), _) => Outcome::Error,
                        (None, true) => Outcome::Cancelled,
                        (None, false) => Outcome::Done,
                    };
                    if a.observers.needs_end(true) {
                        if let Err(e) = observations::send(&stage_txs, cfg.reader_rank, &mut next_seq, lane_idx, a, Observation::End) {
                            fatal = Some(e);
                            break 'main;
                        }
                    }
                    a.end_told = Some(if alone { n_stages } else { 0 });
                    let end = Microbatch::LaneNote { lane: lane_idx, note: LaneNote::End(outcome) };
                    if let Err(e) = broadcast_all(end, &stage_txs) {
                        fatal = Some(e);
                        break 'main;
                    }
                    pending_control_acks += n_stages;
                }
                if retire && lanes[lane_idx].as_ref().is_some_and(|a| a.end_told == Some(0)) {
                    let mut done = lanes[lane_idx].take().unwrap();
                    let _ = drafter.reset_lane(lane_idx);

                    // (a reply that was cut short, by the client, a stop string or a thinking budget,
                    // leaves the positions its prompt was read to as they are)
                    let clean_for_reuse = cfg.enable_prefix_reuse
                        && done.lane_error.is_none()
                        && done.saved_prompt_checkpoint.is_some();

                    // A lone text reply can leave before multi-user checkpoint export.
                    // Keep its lane reserved until every synchronous READ copy finishes.
                    let after_reply = clean_for_reuse && cfg.prefix_checkpoints && cfg.max_lanes > 1
                        && done.image_digests.is_empty() && done.host_report.is_some()
                        && lanes.iter().all(Option::is_none);
                    if clean_for_reuse {
                        if let Some(pos) = done.pending_rollback.take() {
                            let rb = Microbatch::RollbackLane { lane: lane_idx, accepted_pos: pos };
                            if let Err(e) = broadcast_all(rb, &stage_txs) {
                                fatal = Some(e);
                                break 'main;
                            }
                            pending_control_acks += n_stages;
                        }
                        if let (Some(host), Some(mut report)) = (&mut prefix.host, done.host_report.filter(|_| !after_reply)) {
                            let mut link = host::Link::new(&stage_txs, &mut next_seq, lane_idx);
                            if let Err(e) = host.save(&mut link, &done, &mut captures[lane_idx], &mut report) {
                                fail_job(&mut done.job, e.clone());
                                fatal = Some(e);
                                break 'main;
                            }
                            prefix.stats.files = host.file_stats();
                            done.host_report = Some(report);
                        }
                        if let Some(prompt_tokens) = done.saved_prompt_checkpoint.take() {
                            let all_digests = std::mem::take(&mut done.image_digests);
                            let img_starts = std::mem::take(&mut done.image_start_positions);
                            if let Some(pos) = done.saved_boundary {
                                prefix.save_lane(lane_idx, Some(prompt_tokens[..pos].to_vec()));
                            }
                            if let Some(pre_pos) = done.saved_pre_end_pos {
                                if pre_pos > 0 && pre_pos < prompt_tokens.len() {
                                    let pre_digests =
                                        digests_before(&all_digests, &img_starts, pre_pos);
                                    prefix.save_lane_with_images(
                                        lane_idx,
                                        Some(prompt_tokens[..pre_pos].to_vec()),
                                        pre_digests,
                                    );
                                }
                            }
                            prefix.save_lane_with_images(
                                lane_idx,
                                Some(prompt_tokens),
                                all_digests,
                            );
                            prefix.note_mtp_slots(lane_idx, done.mtp_primed_until, &done.history);
                        }
                    } else {
                        prefix.clear_lane(lane_idx);
                        let reset = Microbatch::ResetLane { lane: lane_idx };
                        if let Err(e) = broadcast_all(reset, &stage_txs) {
                            fatal = Some(e);
                            break 'main;
                        }
                        pending_control_acks += n_stages;
                    }

                    let total_ms = done.started_at.elapsed().as_secs_f64() * 1000.0;
                    let ttft_ms = done
                        .first_token_at
                        .map_or(total_ms, |t| t.duration_since(done.started_at).as_secs_f64() * 1000.0);
                    waits.report(lane_idx, total_ms, ttft_ms);
                    let decode_ms = (total_ms - ttft_ms).max(0.0);
                    let prompt_len = done.prompt_len();
                    let decode_toks = done.emitted_tokens.len().saturating_sub(1);
                    let host_tier = prefix.host.as_mut().zip(done.host_report)
                        .map(|(h, r)| h.finish(r, prompt_len, ttft_ms));
                    let report = if let Some(err) = done.lane_error.take() {
                        Err(err)
                    } else {
                        // (a cancelled reply ends with the report of what it wrote, like on every
                        // engine: the server cuts a reply this way itself)
                        Ok(GenReport {
                            prompt_tokens: prompt_len,
                            generated_tokens: std::mem::take(&mut done.emitted_tokens),
                            ttft_ms,
                            prefill_tok_s: if ttft_ms > 0.0 {
                                prompt_len.saturating_sub(done.reused_tokens) as f64
                                    / (ttft_ms / 1000.0)
                            } else {
                                0.0
                            },
                            decode_ms,
                            decode_tok_s: if decode_ms > 0.0 {
                                decode_toks as f64 / (decode_ms / 1000.0)
                            } else {
                                0.0
                            },
                            ms_per_step: if done.launches > 0 {
                                decode_ms / done.launches as f64
                            } else {
                                0.0
                            },
                            stopped_by_eos: done.hit_eos,
                            stopped_by_cancel: done.cancelling,
                            launches: done.launches,
                            tokens_per_launch: if done.launches > 0 {
                                decode_toks as f64 / done.launches as f64
                            } else {
                                0.0
                            },
                            drafted: done.drafted_total,
                            draft_accepted: done.accepted_total,
                            reused_tokens: done.reused_tokens as u64,
                            prefix_common: done.prefix_lcp as u64,
                            forks: std::mem::take(&mut done.forks),
                            host_tier: done.host_report,
                            method: "nemochonk-direct".to_owned(),
                            ..GenReport::default()
                        })
                    };
                    (done.job.out)(LaneOut::Done(Box::new(LaneDone {
                        report,
                        vision: done.vision_report.take(),
                        prefix: Some(prefix.stats().clone()),
                        host_tier,
                    })));
                    // TODO(proof #1217): no admission can replace this lane before export returns.
                    if after_reply {
                        if let (Some(host), Some(mut report)) = (&mut prefix.host, done.host_report) {
                            let mut link = host::Link::new(&stage_txs, &mut next_seq, lane_idx)
                                .report_export(live);
                            let export = host.save(&mut link, &done, &mut captures[lane_idx], &mut report)
                                .and_then(|()| link.finish_export());
                            if let Err(e) = export {
                                live.set_phase("closing", "Draining a failed checkpoint export");
                                fatal = Some(format!("post-reply checkpoint export failed: {e}"));
                                break 'main;
                            }
                            prefix.stats.files = host.file_stats();
                        }
                    }
                }
            }

            publish_lane_views(&lanes, feed, &mut last_views);

            // 3. Issue any deferred rollbacks for lanes with in_flight == 0.
            for lane_idx in 0..cfg.max_lanes {
                if let Some(active) = lanes[lane_idx].as_mut() {
                    if active.in_flight == 0 && !active.draft_in_flight {
                        if let Some(pos) = active.pending_rollback.take() {
                            let rb = Microbatch::RollbackLane { lane: lane_idx, accepted_pos: pos };
                            if let Err(e) = broadcast_all(rb, &stage_txs) {
                                fatal = Some(e);
                                break 'main;
                            }
                            pending_control_acks += n_stages;
                        }
                    }
                }
            }

            // 4. If all lanes are idle and drained, loop back to step 1 so `feed.head(true)` decides
            //    whether another request arrived or the session ends (`FeedHead::End`).
            let any_active = lanes.iter().any(Option::is_some);
            let any_draft_in_flight = lanes.iter().flatten().any(|a| a.draft_in_flight);
            if !any_active
                && pending_vision_job.is_none()
                && in_flight_total == 0
                && !any_draft_in_flight
                && pending_control_acks == 0
            {
                if !captured && captures.iter().any(|q| !q.is_empty()) {
                    // No card event can wake an idle scheduler while the writer holds both windows.
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                continue 'main;
            }

            // 5. Fill the N-card pipeline up to `max_in_flight` concurrent microbatches!
            //    Steps and prompt tiles are counted apart: a card runs a step between two programs
            //    of a tile, so neither kind takes the other's place and both keep all cards busy.
            //    New work pauses only while a waiting vision job drains the current wave. It does not
            //    wait for the answers to rollbacks and resets: every card keeps the order of a lane.
            // A configured spare lane must not change a lone user's dispatch.
            let multiple = lanes.iter().flatten().filter(|a| !a.finished && !a.cancelling).nth(1).is_some();
            let packed = packed && multiple;
            let batched = batched && multiple;
            let fair_prefill = fair_prefill && multiple && lanes.iter().flatten()
                .filter(|a| a.has_more_prompt_to_inject()).nth(1).is_some();
            // A packed program binds an ordered set of lane addresses. Stabilize that set
            // independently of whether the pipeline counts physical waves or logical lanes.
            // Only an active `cfg.wave_pack` requests multi-stage cohort sizing; `interleave`
            // with explicit `wave_pack = false` keeps the existing width-4 slot grouping.
            // TODO(proof #1217): grouping only restricts ready choices, never the ring limits.
            let stage_waves = if cfg.wave_pack && n_stages > 1 { n_stages } else { 1 };
            let cohort_threshold = if stage_waves > 1 { stage_waves } else { packed_cap };
            let mut groups = if packed && (interleave || cfg.max_lanes > cohort_threshold) {
                waves::Cohorts::decoding(&lanes, &cfg, stage_waves, packed_cap)
            } else { None };
            let mut ready = batching::Ready::default();
            let mut drafted_entry = None;
            // How long the first held step still waits, as the last choice below saw it.
            let mut wake = None;
            while pending_vision_job.is_none() {
                // Wave packing still paces individual lanes when spread is off.
                // TODO(proof #1217): a cohort waits only when spread is enabled.
                let decode_pace = entry_pace.as_ref().filter(|_| groups.is_none() || cfg.spread_lanes);
                let now_us = if decode_pace.is_some() { pace_now() } else { 0 };
                let pick_decode = || {
                    #[cfg(test)]
                    if cfg.synchronize_first_decode && stats.total_decode_steps == 0
                        && (any_draft_in_flight || lanes.iter().flatten().any(|a| a.prompt_committed < a.prompt_len()))
                    {
                        return (None, None);
                    }
                    if let Some(g) = &groups {
                        return g.next_paced(next_decode_rr, decode_pace, now_us);
                    }
                    let ready = (0..cfg.max_lanes).filter_map(|off| {
                        let idx = (next_decode_rr + off) % cfg.max_lanes;
                        let lane = lanes[idx].as_ref()?;
                        lane.ready_for_decode_inject()
                            .then_some((idx, lane.has_pending_verify_drafts(&cfg)))
                    });
                    waves::next_step(ready, decode_pace, now_us)
                };
                let short_prompt_cap = (cfg.tile_rows as usize / 4).max(64);
                let pick_tile = || -> Option<usize> {
                    // TODO(proof #1217): rotate after one tile, never bypass a waiting prompt for a shorter tail.
                    if fair_prefill {
                        return (0..cfg.max_lanes)
                            .map(|off| (next_tile_rr + off) % cfg.max_lanes)
                            .find(|&idx| lanes[idx].as_ref().is_some_and(ActiveLane::has_more_prompt_to_inject));
                    }
                    // Prefer any lane whose remaining prompt fits in one short tile so interactive
                    // chat users never stall behind a long multi-tile prompt's first 1K tile.
                    for off in 0..cfg.max_lanes {
                        let idx = (next_tile_rr + off) % cfg.max_lanes;
                        if let Some(a) = lanes[idx].as_ref() {
                            if a.has_more_prompt_to_inject()
                                && a.prompt_len().saturating_sub(a.prompt_injected)
                                    <= short_prompt_cap
                            {
                                return Some(idx);
                            }
                        }
                    }
                    for off in 0..cfg.max_lanes {
                        let idx = (next_tile_rr + off) % cfg.max_lanes;
                        if lanes[idx].as_ref().is_some_and(ActiveLane::has_more_prompt_to_inject) {
                            return Some(idx);
                        }
                    }
                    None
                };

                let steps_in_flight = in_flight_total - tiles_in_flight;
                // Start draining to the mixed ring limit as soon as a prompt is waiting.
                // Refilling every free step slot first could indefinitely postpone its first tile.
                let mixing = tiles_in_flight != 0
                    || (wave_pack && lanes.iter().flatten().any(ActiveLane::has_more_prompt_to_inject));
                let step_limit = if mixing { mixed_limit } else { max_in_flight };
                let (occupied, step_limit) = if wave_pack {
                    (decode_waves_in_flight.depth(), step_limit.min(n_stages))
                } else {
                    (steps_in_flight - ready.len(), step_limit)
                };
                // A final tile can turn into a decode at the next completion. Leave at
                // most one tile ahead of those steps, including while their drafts run.
                // TODO(proof #1217): fair prefill never enlarges either ring's in-flight limit.
                let decoding = (fair_prefill || wave_pack) && lanes.iter().flatten().any(|a|
                    !a.finished && !a.cancelling && a.prompt_injected == a.prompt_len()
                );
                // The test-only initial barrier cannot yield a step before all prompts finish.
                #[cfg(test)]
                let decoding = decoding && !(cfg.synchronize_first_decode && stats.total_decode_steps == 0);
                let tile_limit = if interleave && decoding {
                    usize::from(turns.tile_allowed())
                } else if fair_prefill && decoding {
                    1
                } else if steps_in_flight != 0 || (wave_pack && decoding) {
                    // A single remaining long prompt must also leave room for the next decode.
                    mixed_limit
                } else { max_in_flight };
                let (decode_cand, wait) = if occupied < step_limit && (!wave_pack || tiles_in_flight <= mixed_limit)
                    && (!interleave || turns.step_allowed(tiles_in_flight))
                {
                    pick_decode()
                } else { (None, None) };
                wake = wait;
                // TODO(proof #1217): flush *before* selecting a lane that would need a second slot.
                // Recheck capacity and pace after every broadcast, including a short row-limited wave.
                let flush = if groups.as_ref().is_some_and(|g| g.between_groups()) && ready.has_work() {
                    true
                } else if let Some(idx) = decode_cand.filter(|_| wave_pack && packed && ready.len() > 0) {
                    let cap = if groups.is_some() {
                        packed_cap
                    } else {
                        let eligible = lanes.iter().enumerate().filter(|(idx, lane)| lane.as_ref().is_some_and(|a|
                            a.ready_for_decode_inject() && (!a.has_pending_verify_drafts(&cfg)
                                || decode_pace.and_then(|p| p.wait_us(*idx, now_us)).is_none())
                        )).count();
                        waves::wave_cap(ready.len() + eligible, step_limit - occupied, packed_cap)
                    };
                    let next = lanes[idx].as_ref().unwrap();
                    let width = if next.pending_drafts.is_some() {
                        next.pending_verify_width(&cfg)
                    } else if !next.spec_enabled() {
                        0
                    } else if cfg.builtin_mtp_depth > 0 {
                        cfg.builtin_mtp_depth.max(cfg.prompt_lookup_max).min(next.draft_capacity(cfg.max_ctx))
                    } else {
                        drafter.kind().max_draft_k().min(next.job.params.draft_tokens.most())
                    };
                    ready.len() >= cap || ready.rows().saturating_add(1).saturating_add(width) > row_limit
                } else {
                    ready.len() == packed_cap
                };
                // Flush before any tile. A group enters as one physical step for lane pacing.
                if decode_cand.is_none() || flush {
                    let mut flushed_step = false;
                    if let Some(step) = ready.take_step() {
                        flushed_step = true;
                        if wave_pack { decode_waves_in_flight.enter(&step, &mut stats); }
                        if interleave { turns.step(); }
                        if let Err(e) = broadcast_all(step, &stage_txs) {
                            fatal = Some(e);
                            break 'main;
                        }
                        if let (Some(p), Some(lane)) = (entry_pace.as_mut(), drafted_entry.take()) {
                            p.entered(lane, pace_now());
                        }
                    }
                    for draft in ready.take_drafts() {
                        if stage_txs[n_stages - 1].send(draft).is_err() {
                            fatal = Some("last stage pump exited unexpectedly".into());
                            break 'main;
                        }
                    }
                    if decode_cand.is_some() || (flushed_step && wake.is_some()) {
                        continue;
                    }
                }
                let tile_cand = (tiles_in_flight < tile_limit && (!wave_pack || decode_waves_in_flight.depth() <= mixed_limit))
                    .then(pick_tile).flatten();
                if decode_cand.is_none() && tile_cand.is_none() {
                    break;
                }
                if decode_cand.is_none() {
                    let lane_idx = tile_cand.unwrap();
                    next_tile_rr = (lane_idx + 1) % cfg.max_lanes;

                    let active = lanes[lane_idx].as_mut().unwrap();
                    let start = active.prompt_injected;
                    let save_pre_end = cfg.enable_prefix_reuse
                        && active.job.params.cache_prompt
                        && prefix.saves_pre_end_checkpoints()
                        && !active.suppress_pre_end_split;
                    let eff_tile_rows = cfg.rows_per_tile(active.prompt_len(), active.reused_tokens);
                    // TODO(proof #1217): a file checkpoint ends on the requested whole tile before the last token.
                    let anchor = prefix.host.as_ref()
                        .filter(|_| save_pre_end && active.image_digests.is_empty())
                        .and_then(|h| h.anchor(active.prompt_len(), cfg.prefix_checkpoints));
                    // TODO(proof #1217): the extra point is a full tile strictly before the anchor and uses an existing READ slot.
                    let boundary = prefix.host.as_ref()
                        .filter(|_| cfg.prefix_checkpoints && save_pre_end && active.image_digests.is_empty()
                            && active.saved_boundary.is_none())
                        .and_then(|h| h.boundary(active.prompt_len()));
                    let (take, save_after) = match anchor {
                        Some(row) if row > start => {
                            let take = (row - start).min(eff_tile_rows as usize);
                            (take, start + take == row)
                        }
                        _ => plan_prompt_tile(
                            start,
                            active.prompt_len(),
                            eff_tile_rows as usize,
                            save_pre_end,
                            cfg.prefill_buckets,
                            cfg.mask_tail,
                            cfg.tiles.rest_rows(eff_tile_rows),
                        ),
                    };
                    let tokens = active.job.prompt[start..start + take].to_vec();
                    let is_last = start + take == active.prompt_len();
                    // Online HBM MTP priming during prefill (zero wire-protocol change):
                    // - On `n_stages >= 2`, rank `N - 1` receives shifted `prompt[start+1..min(start+take+1, L)]`
                    //   so every prompt row `0..L-1` is primed directly from `s_hall` in HBM during
                    //   prefill (`prime_tokens = []` on the very first `MtpDraft`!).
                    // - On `n_stages == 1`, non-last tiles send `prompt[start..start+take+1]` (`len == take + 1`)
                    //   to prime all full tiles online; the last tile keeps `len == take` and primes its
                    //   `<= tile_rows - 1` tail via cached `PrimeBatch`.
                    // TODO(proof #1217): `online_mtp_primed_rows` equals the exact count
                    // primed on rank `N - 1` so `active.mtp_primed_until` stays in lockstep with
                    // `DirectStageBackend`'s `pending_mtp_h_base` and `mtp_pos`.
                    let keep_mtp = active.host_report.is_some() && prefix.host.as_ref().is_some_and(|h| h.mtp);
                    let (mtp_prime_tokens, online_mtp_primed_rows) = if cfg.builtin_mtp_depth > 0 || keep_mtp {
                        if n_stages >= 2 {
                            let prime_end = (start + take + 1).min(active.prompt_len());
                            if start + 1 < prime_end {
                                let toks = active.job.prompt[start + 1..prime_end].to_vec();
                                let n = toks.len();
                                (toks, n)
                            } else {
                                (Vec::new(), 0)
                            }
                        } else if !is_last {
                            (active.job.prompt[start..start + take + 1].to_vec(), take)
                        } else {
                            (Vec::new(), 0)
                        }
                    } else {
                        (Vec::new(), 0)
                    };
                    let want_logits = is_last && active.want_logits();
                    // At this point the lane is reset or restored. No summaries
                    // are retained from an earlier owner, even on a cache hit.
                    if cfg.prefill_keys && cfg.max_lanes == 1 && cfg.reader_rank.is_some()
                        && active.observers == observations::Started::None
                        && active.max_tokens() != 0 && (start != 0 || !is_last)
                        && active.job.params.insight.is_some()
                        && cfg.observes(active)
                    {
                        if let Err(e) = observations::send(
                            &stage_txs, cfg.reader_rank, &mut next_seq, lane_idx, active, Observation::Prefill,
                        ) {
                            fatal = Some(e);
                            break 'main;
                        }
                        active.observers = observations::Started::Owner;
                    }
                    active.prompt_injected += take;
                    active.in_flight += 1;
                    tiles_in_flight += 1;
                    if interleave { turns.tile(); }

                    let seq = next_seq;
                    next_seq += 1;
                    let item = Microbatch::Tile {
                        step_seq: seq,
                        lane: lane_idx,
                        start_pos: start as u64,
                        active_rows: take as u32,
                        tile_rows: eff_tile_rows,
                        tokens,
                        mtp_prime_tokens,
                        online_mtp_primed_rows,
                        is_last_prompt_tile: is_last,
                        want_logits,
                    };
                    if let Err(e) = broadcast_all(item.clone(), &stage_txs) {
                        fatal = Some(e);
                        break 'main;
                    }
                    if save_after || boundary == Some(start + take) {
                        let pre_pos = start + take;
                        let save = Microbatch::SaveLaneCheckpoint {
                            lane: lane_idx,
                            pos: pre_pos as u64,
                        };
                        if let Err(e) = broadcast_all(save, &stage_txs) {
                            fatal = Some(e);
                            break 'main;
                        }
                        pending_control_acks += n_stages;
                        if save_after {
                            active.saved_pre_end_pos = Some(pre_pos);
                            active.suppress_pre_end_split = true;
                        } else {
                            active.saved_boundary = Some(pre_pos);
                        }
                    }
                    pending_compute.insert(
                        seq,
                        StageCompleted {
                            stage_count: 0,
                            item,
                            output_tokens: Vec::new(),
                            output_token: None,
                            logits_f32: Vec::new(),
                            lists: Vec::new(),
                            stage_compute_us: vec![0.0; n_stages],
                            hops: Vec::new(),
                            started_at: Instant::now(),
                        },
                    );
                    in_flight_total += 1;
                    stats.total_microbatches += 1;
                    stats.total_tiles += 1;
                    stats.peak_pipeline_depth = stats.peak_pipeline_depth.max(in_flight_total);
                } else {
                    let lane_idx = decode_cand.unwrap();
                    let cohort = groups.as_mut().map_or_else(waves::LaneSet::default, |g| g.take(lane_idx));
                    next_decode_rr = (lane_idx + 1) % cfg.max_lanes;

                    let active = lanes[lane_idx].as_mut().unwrap();
                    active.grouped = cohort;
                    let eos = active.eos_tokens(cfg.eos_id);
                    let rem_tok = active.max_tokens().saturating_sub(active.emitted_tokens.len());
                    let rem_ctx = verify_draft_room(active.committed_pos, cfg.max_ctx);
                    let anchor_token = active.last_token.unwrap();
                    let scores = active.scores(cfg.vocab_size);

                    // Draft selection using the shared `LanePace` rule (`direct_lanes::LanePace`):
                    //  1) If K=0 / non_speculative -> empty drafts.
                    //  2) Already-fetched `pending_drafts` from an in-flight `MtpDraft` proceed.
                    //  3) Try the host suffix before pacing neural drafts, even on the first step.
                    //  4) Otherwise ask the shared `LanePace` (unless the request names the number of
                    //     its drafts, `ActiveLane::fixed_drafts`): when measured drafted steps cost
                    //     more time per token than K=0, `LanePace` returns `Way::Step` and pauses
                    //     drafting until the next trial, producing identical tokens.
                    let has_drafter = cfg.builtin_mtp_depth > 0
                        || drafter.kind() != DrafterKind::None;
                    let available = active.draft_capacity(cfg.max_ctx);
                    active.lookup_step = false;
                    let drafts = if !active.spec_enabled() || !has_drafter || available == 0 {
                        active.pending_drafts = None;
                        active.draft_started_at = None;
                        Vec::new()
                    } else if let Some(mut d) = active.pending_drafts.take() {
                        d.truncate(available);
                        if !d.is_empty() {
                            let rep = active.grouped.first().unwrap_or(lane_idx);
                            if packed {
                                drafted_entry.get_or_insert(rep);
                            } else if let Some(p) = entry_pace.as_mut() {
                                p.entered(rep, pace_now());
                            }
                        }
                        d
                    } else if let Some(tokens) = lookup_min.and_then(|min| {
                        stats.lookup_attempts += 1;
                        let mut tokens = active.lookup.propose(
                            cfg.prompt_lookup_max.min(available), min, lookup_vocab,
                        )?;
                        if let Some(pos) = tokens.iter().position(|t| eos.contains(t)) {
                            tokens.truncate(pos);
                        }
                        (!tokens.is_empty()).then_some(tokens)
                    }) {
                        stats.lookup_hits += 1;
                        active.lookup_step = true;
                        active.draft_started_at = None;
                        tokens
                    } else if !active.fixed_drafts()
                        && cfg.adaptive_depth
                        && pace.way(std::iter::once(lane_idx), false, true) == Way::Step
                    {
                        active.draft_started_at = None;
                        Vec::new()
                    } else if cfg.builtin_mtp_depth > 0 {
                        let max_k = cfg.builtin_mtp_depth.min(available);
                        let hist_len = active.history.len();
                        let anchor_pos = active.committed_pos;
                        let prime_start = active.mtp_primed_until + 1;
                        let prime_end = hist_len.saturating_sub(1);
                        let prime_tokens = if prime_start < prime_end {
                            active.history[prime_start..prime_end].to_vec()
                        } else {
                            Vec::new()
                        };
                        active.draft_in_flight = true;
                        active.draft_started_at = Some(step_clock());
                        let seq = next_seq;
                        next_seq += 1;
                        let request = DraftRequest {
                            lane: lane_idx,
                            prime_tokens,
                            anchor_pos,
                            anchor_token,
                            depth: max_k,
                            eos_tokens: eos,
                            sample: DraftSampleSpec::from_gen_params(&active.job.params),
                        };
                        if batched {
                            ready.draft(seq, request, cfg.max_ctx);
                        } else if stage_txs[n_stages - 1].send(Microbatch::MtpDraft { step_seq: seq, request }).is_err() {
                            fatal = Some("last stage pump exited unexpectedly".into());
                            break 'main;
                        }
                        continue;
                    } else {
                        let t_draft = step_clock();
                        let dctx = DraftContext {
                            lane: lane_idx,
                            anchor_pos: active.committed_pos,
                            anchor_token,
                            remaining_tokens: rem_tok.min(active.job.params.draft_tokens.most().saturating_add(1)),
                            remaining_ctx: rem_ctx,
                            eos_tokens: &eos,
                        };
                        match drafter.propose(&dctx) {
                            Ok(d) => {
                                active.draft_started_at = (!d.is_empty()).then_some(t_draft);
                                d
                            }
                            Err(e) => {
                                fatal = Some(format!("drafter propose on lane {lane_idx}: {e}"));
                                break 'main;
                            }
                        }
                    };
                    let start_pos = active.committed_pos;
                    active.in_flight += 1;
                    let step_started_at = if !drafts.is_empty() {
                        active.draft_started_at.take().unwrap_or_else(step_clock)
                    } else {
                        active.draft_started_at = None;
                        step_clock()
                    };

                    let seq = next_seq;
                    next_seq += 1;
                    if let Some(t) = &mut trace {
                        t.note("dispatch", seq, start_pos, 1 + drafts.len() as u64);
                    }
                    let item = Microbatch::Decode {
                        step_seq: seq,
                        lane: lane_idx,
                        start_pos,
                        anchor_token,
                        drafts,
                        scores,
                    };
                    if packed && ready.can_add(&item, row_limit, packed_cap) {
                        ready.push(item.clone());
                    } else {
                        if let Some(step) = ready.take_step() {
                            if wave_pack {
                                fatal = Some("decode exceeded its declared wave row bound".into());
                                break 'main;
                            }
                            if let Err(e) = broadcast_all(step, &stage_txs) {
                                fatal = Some(e);
                                break 'main;
                            }
                        }
                        if wave_pack { decode_waves_in_flight.enter(&item, &mut stats); }
                        if interleave { turns.step(); }
                        if let Err(e) = broadcast_all(item.clone(), &stage_txs) {
                            fatal = Some(e);
                            break 'main;
                        }
                        if let (Some(p), Some(lane)) = (entry_pace.as_mut(), drafted_entry.take()) {
                            p.entered(lane, pace_now());
                        }
                    }
                    pending_compute.insert(
                        seq,
                        StageCompleted {
                            stage_count: 0,
                            item,
                            output_tokens: Vec::new(),
                            output_token: None,
                            logits_f32: Vec::new(),
                            lists: Vec::new(),
                            stage_compute_us: vec![0.0; n_stages],
                            hops: Vec::new(),
                            started_at: step_started_at,
                        },
                    );
                    in_flight_total += 1;
                    stats.total_microbatches += 1;
                    stats.total_decode_steps += 1;
                    stats.peak_pipeline_depth = stats.peak_pipeline_depth.max(in_flight_total);
                }
            }

            // 6. Wait for the next stage completion (non-blocking drain of all ready completions).
            let steps = pending_compute.values().any(|c| matches!(c.item, Microbatch::Decode { .. }))
                || lanes.iter().flatten().any(|a| a.unread.is_some());
            let waiting_for = if steps {
                Phase::Verify
            } else if lanes.iter().flatten().any(|a| a.draft_in_flight) {
                Phase::Draft
            } else {
                Phase::Other
            };
            live_profile::part(waiting_for);
            let wait_started = waits.start();
            // Use the selection's own deadline. Sampling again here can lose
            // the last held step when no card has a reply outstanding.
            stats.paced_waits += u64::from(wake.is_some());
            let first = match wake {
                None => crate::threads::recv(&done_rx).map_err(|_| ()),
                Some(us) => match done_rx.recv_timeout(std::time::Duration::from_micros(us)) {
                    Ok(msg) => Ok(msg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        waits.add(wait_started, 3);
                        live_profile::part(Phase::Other);
                        continue 'main;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => Err(()),
                },
            };
            let first = match first {
                Ok(msg) => msg,
                Err(()) => {
                    fatal = Some("all pipeline stage pumps closed unexpectedly".into());
                    break 'main;
                }
            };
            waits.end(wait_started, waiting_for);
            live_profile::part(Phase::Other);
            let mut batch = VecDeque::from([first]);
            while let Ok(more) = done_rx.try_recv() {
                batch.push_back(more);
            }

            // While processing callbacks more lanes may have become ready. Drain those
            // completions too, without waiting for an unfinished lane or prompt.
            while let Some(msg) = batch.pop_front().or_else(|| {
                if packed || batched { done_rx.try_recv().ok() } else { None }
            }) {
                let (rank, rep, item) = match msg {
                    Ok(v) => v,
                    Err(e) => {
                        fatal = Some(e);
                        break 'main;
                    }
                };
                if let Microbatch::Packed(steps) = item {
                    if let Err(e) = batching::split_step(rank, rep, steps, &mut batch) {
                        fatal = Some(e);
                        break 'main;
                    }
                    continue;
                }
                // A step every card finished, what its picks came to, and rows read since.
                let mut verify: Option<(StageCompleted, PickedSoFar, Vec<u16>)> = None;
                match rep {
                    WorkerReply::Ack => {
                        pending_control_acks = pending_control_acks.saturating_sub(1);
                    }
                    WorkerReply::LaneNoted { lane, .. } => {
                        pending_control_acks = pending_control_acks.saturating_sub(1);
                        if let Some(left) = lanes[lane].as_mut().and_then(|a| a.end_told.as_mut()) {
                            *left = left.saturating_sub(1);
                        }
                    }
                    WorkerReply::DraftBatchDone { drafts, compute_us, .. } => {
                        let Microbatch::DraftBatch { requests, .. } = item else {
                            fatal = Some("unexpected MTP batch reply".into());
                            break 'main;
                        };
                        if requests.len() != drafts.len() {
                            fatal = Some("missing lane in MTP batch reply".into());
                            break 'main;
                        }
                        if let Some(p) = entry_pace.as_mut() {
                            p.note_draft(compute_us);
                        }
                        let depth = batching::batch_depth(&requests);
                        if requests.iter().any(|r| r.depth != depth) {
                            stats.mixed_depth_draft_batches += 1;
                        }
                        for (r, mut tokens) in requests.into_iter().zip(drafts) {
                            // TODO(proof #1217): only the requested prefix, or fewer
                            // tokens on EOS, can reach verification and acceptance accounting.
                            tokens.truncate(r.depth);
                            if let Some(active) = lanes[r.lane].as_mut() {
                                active.finish_draft(tokens);
                            }
                        }
                    }
                    WorkerReply::DraftDone { draft_tokens, compute_us, .. } => {
                        if let Microbatch::MtpDraft { request, .. } = item {
                            if request.depth == 0 {
                                pending_control_acks = pending_control_acks.saturating_sub(1);
                            } else {
                                if let Some(p) = entry_pace.as_mut() {
                                    p.note_draft(compute_us);
                                }
                                if let Some(active) = lanes[request.lane].as_mut() {
                                    active.finish_draft(draft_tokens);
                                }
                            }
                        }
                    }
                    WorkerReply::ScoresRead { rows_bf16, .. } => {
                        let Microbatch::ReadScores { lane, .. } = item else {
                            fatal = Some(format!("scores nobody asked for from card {rank}"));
                            break 'main;
                        };
                        if let Some((done, so_far)) = lanes[lane].as_mut().and_then(|a| a.unread.take()) {
                            verify = Some((done, so_far, rows_bf16));
                        }
                    }
                    WorkerReply::StepDone {
                        step_seq,
                        output_tokens,
                        logits_f32,
                        lists,
                        compute_us,
                        rx_hop,
                        tx_hop,
                        ..
                    } => {
                        let entry = pending_compute.get_mut(&step_seq).ok_or_else(|| {
                            format!("unexpected StepDone seq {step_seq} from card {rank}")
                        })?;
                        entry.stage_count += 1;
                        entry.stage_compute_us[rank] = compute_us;
                        if let Some(h) = rx_hop {
                            entry.hops.push(h);
                        }
                        if let Some(h) = tx_hop {
                            entry.hops.push(h);
                        }
                        if rank + 1 == n_stages {
                            entry.output_tokens = output_tokens;
                            entry.logits_f32 = logits_f32;
                            entry.lists = lists;
                            let drafted = matches!(&entry.item, Microbatch::Decode { lane, drafts, .. }
                                if !drafts.is_empty() && (!wave_pack || decode_waves_in_flight.timed(*lane)));
                            if let (Some(p), true) = (entry_pace.as_mut(), drafted) {
                                p.note_step(compute_us);
                            }
                        }
                        if entry.stage_count == n_stages {
                            if let Some(t) = &mut trace {
                                t.note("complete", step_seq, 0, 0);
                            }
                            let done = pending_compute.remove(&step_seq).unwrap();
                            if wave_pack {
                                let Microbatch::Decode { lane, .. } = &done.item else {
                                    fatal = Some(format!("unexpected step completion for tile {step_seq}"));
                                    break 'main;
                                };
                                decode_waves_in_flight.complete(*lane);
                            }
                            stats.total_hops += done.hops.len() as u64;
                            verify = Some((done, PickedSoFar::default(), Vec::new()));
                        }
                    }
                    WorkerReply::TileDone {
                        step_seq,
                        output_token,
                        logits_f32,
                        compute_us,
                        rx_hop,
                        tx_hop,
                        ..
                    } => {
                        let entry = pending_compute.get_mut(&step_seq).ok_or_else(|| {
                            format!("unexpected TileDone seq {step_seq} from card {rank}")
                        })?;
                        entry.stage_count += 1;
                        entry.stage_compute_us[rank] = compute_us;
                        if let Some(h) = rx_hop {
                            entry.hops.push(h);
                        }
                        if let Some(h) = tx_hop {
                            entry.hops.push(h);
                        }
                        if rank + 1 == n_stages {
                            entry.output_token = output_token;
                            entry.logits_f32 = logits_f32;
                        }
                        if entry.stage_count == n_stages {
                            let done = pending_compute.remove(&step_seq).unwrap();
                            in_flight_total -= 1;
                            stats.total_hops += done.hops.len() as u64;

                            if let Microbatch::Tile {
                                lane,
                                start_pos,
                                active_rows,
                                tokens,
                                online_mtp_primed_rows,
                                is_last_prompt_tile,
                                want_logits,
                                ..
                            } = done.item
                            {
                                tiles_in_flight = tiles_in_flight.saturating_sub(1);
                                if let Some(active) = lanes[lane].as_mut() {
                                    active.in_flight -= 1;
                                    active.prompt_committed += active_rows as usize;
                                    active.committed_pos = active.prompt_committed as u64;
                                    active.committed_tokens.extend_from_slice(&tokens);
                                    if online_mtp_primed_rows > 0 {
                                        active.mtp_primed_until = active
                                            .mtp_primed_until
                                            .max(start_pos as usize + online_mtp_primed_rows);
                                    }
                                    if !active.cancelled() && !active.finished {
                                        (active.job.out)(LaneOut::PromptRead {
                                            rows: active.prompt_committed as u64,
                                            cached: active.reused_tokens as u64,
                                        });
                                        // The progress callback itself can cancel. Drain already submitted
                                        // tiles without publishing a checkpoint or the first token.
                                        if !active.cancelled() && is_last_prompt_tile {
                                            if cfg.enable_prefix_reuse
                                                && active.job.params.cache_prompt
                                                && active.prompt_len() > 0
                                            {
                                                let ckpt_pos = active.prompt_len() as u64;
                                                let save = Microbatch::SaveLaneCheckpoint {
                                                    lane,
                                                    pos: ckpt_pos,
                                                };
                                                if let Err(e) = broadcast_all(save, &stage_txs) {
                                                    fatal = Some(e);
                                                    break 'main;
                                                }
                                                pending_control_acks += n_stages;
                                                active.saved_prompt_checkpoint =
                                                    Some(active.job.prompt.clone());
                                            }
                                            if active.max_tokens() == 0 {
                                                active.first_token_at = Some(Instant::now());
                                                active.finished = true;
                                            } else {
                                                let first_tok_res: Result<i32, String> = (|| {
                                                    if want_logits {
                                                        let vocab = if cfg.vocab_size > 0 {
                                                            cfg.vocab_size
                                                        } else {
                                                            done.logits_f32.len()
                                                        };
                                                        if vocab == 0 || done.logits_f32.len() != vocab {
                                                            return Err(format!(
                                                                "last prompt tile expected {vocab} logits, got {}",
                                                                done.logits_f32.len()
                                                            ));
                                                        }
                                                        let prompt_len = active.prompt_len();
                                                        let pos = u32::try_from(prompt_len)
                                                            .map_err(|_| "prompt position overflow".to_string())?;
                                                        let noise = pos
                                                            .checked_sub(1)
                                                            .ok_or_else(|| "empty prompt".to_string())?;
                                                        let picker = active.picker.as_mut().ok_or_else(|| {
                                                            "internal: missing host picker for prompt tile".to_string()
                                                        })?;
                                                        picker.pick_checked_row_f32(
                                                            &active.job.params,
                                                            &done.logits_f32,
                                                            prompt_len,
                                                            pos,
                                                            noise,
                                                            &mut active.forks,
                                                        )
                                                    } else {
                                                        done.output_token.ok_or_else(|| {
                                                            format!(
                                                                "last prompt tile on lane {lane} returned no first token"
                                                            )
                                                        })
                                                    }
                                                })();

                                                match first_tok_res {
                                                    Ok(first_tok) => {
                                                        if cfg.observes(active) {
                                                            if let Err(e) = observations::send(&stage_txs, cfg.reader_rank, &mut next_seq, lane, active, Observation::Begin {
                                                                prompt: active.job.prompt.clone(),
                                                                cached: active.reused_tokens as u64,
                                                                base: active.job.params.insight.as_ref().map(|t| t.base()),
                                                            }) {
                                                                fatal = Some(e);
                                                                break 'main;
                                                            }
                                                            active.observers = observations::Started::All;
                                                        }
                                                        active.first_token_at = Some(Instant::now());
                                                        active.emitted_tokens.push(first_tok);
                                                        active.last_token = Some(first_tok);
                                                        active.lookup.push(first_tok);
                                                        active.history.push(first_tok);
                                                        drafter.feed_prompt(lane, &active.job.prompt)?;
                                                        drafter.commit(lane, &[first_tok], active.committed_pos)?;
                                                        let eos = active.eos_tokens(cfg.eos_id);
                                                        (active.job.out)(LaneOut::Token(first_tok));
                                                        if eos.contains(&first_tok)
                                                            || active.emitted_tokens.len() >= active.max_tokens()
                                                            || active.committed_pos + 1 >= cfg.max_ctx
                                                        {
                                                            active.hit_eos = eos.contains(&first_tok);
                                                            active.finished = true;
                                                        }
                                                    }
                                                    Err(e) => {
                                                        active.lane_error = Some(e);
                                                        active.finished = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    other => {
                        let _ = item;
                        fatal = Some(format!("unexpected worker reply on card {rank}: {other:?}"));
                        break 'main;
                    }
                }
                if let Some((done, mut so_far, read)) = verify {
                    in_flight_total -= 1;
                    if let Microbatch::Decode {
                        lane,
                        start_pos,
                        anchor_token,
                        drafts,
                        scores,
                        ..
                    } = &done.item
                    {
                        let (lane, start_pos, anchor_token) = (*lane, *start_pos, *anchor_token);
                        if let Some(active) = lanes[lane].as_mut() {
                            active.in_flight -= 1;
                            if !active.cancelling && !active.finished {
                                let eos = active.eos_tokens(cfg.eos_id);
                                let rem = active.max_tokens().saturating_sub(active.emitted_tokens.len());
                                let outcome_res = if *scores == Scores::None {
                                    verify_draft_block(start_pos, drafts, &done.output_tokens, &eos, rem).map(Some)
                                } else {
                                    let vocab = if cfg.vocab_size > 0 {
                                        cfg.vocab_size
                                    } else {
                                        done.logits_f32.len() / (1 + drafts.len())
                                    };
                                    let count = 1 + drafts.len() as u64;
                                    // Never silently fall back from full FP32 rows (`Scores::Rows`)
                                    // to BF16 lists or kept BF16 rows.
                                    let rows_res = if !read.is_empty() {
                                        if *scores == Scores::Lists {
                                            Ok(StepRows::Bf16(so_far.committed.len(), &read))
                                        } else {
                                            Err("host-picked verify: received BF16 rows when full FP32 rows were required".to_string())
                                        }
                                    } else if done.lists.is_empty() {
                                        stats.picks.whole_rows += count;
                                        Ok(StepRows::Fp32(&done.logits_f32))
                                    } else if *scores == Scores::Lists {
                                        stats.picks.listed_steps += 1;
                                        stats.picks.listed_rows += count;
                                        Ok(StepRows::Lists(&done.lists))
                                    } else {
                                        Err("host-picked verify: received BF16 lists when full FP32 rows were required".to_string())
                                    };
                                    match rows_res {
                                        Ok(rows) => live_profile::during(Phase::Readout, || {
                                            verify_host_picked_step(
                                                active, start_pos, drafts, rows, vocab, &eos, rem, &mut so_far,
                                            )
                                        }),
                                        Err(e) => Err(e),
                                    }
                                };
                                match outcome_res {
                                    Ok(None) => {
                                        // Only the last card has the scores. The step stays in
                                        // flight, so nothing else runs on this lane meanwhile.
                                        let first = so_far.committed.len() as u32;
                                        let rows = 1 + drafts.len() as u32 - first;
                                        stats.picks.undecided_steps += 1;
                                        stats.picks.read_rows += u64::from(rows);
                                        let step_seq = next_seq;
                                        next_seq += 1;
                                        let read = Microbatch::ReadScores { step_seq, lane, first, rows };
                                        if stage_txs[n_stages - 1].send(read).is_err() {
                                            fatal = Some("last stage pump exited unexpectedly".into());
                                            break 'main;
                                        }
                                        active.unread = Some((done, so_far));
                                        active.in_flight += 1;
                                        in_flight_total += 1;
                                        continue;
                                    }
                                    Ok(Some(outcome)) => {
                                        if cfg.observes(active) {
                                            let inputs = std::iter::once(anchor_token).chain(drafts.iter().copied())
                                                .take(outcome.committed.len()).collect();
                                            if let Err(e) = observations::send(&stage_txs, cfg.reader_rank, &mut next_seq, lane, active, Observation::Commit {
                                                pos: start_pos, inputs, outputs: outcome.committed.clone(), layers: vec![],
                                            }) {
                                                fatal = Some(e);
                                                break 'main;
                                            }
                                        }
                                        active.committed_pos = outcome.new_pos;
                                        active.committed_tokens.push(anchor_token);
                                        active.committed_tokens.extend_from_slice(
                                            &drafts[..outcome.accepted],
                                        );
                                        if outcome.needs_rollback {
                                            active.had_rollback = true;
                                            active.pending_rollback = Some(outcome.new_pos);
                                        }
                                        drafter.observe_verify(lane, outcome.drafted, outcome.accepted);
                                        drafter.commit(lane, &outcome.committed, outcome.new_pos)?;
                                        active.launches += 1;
                                        active.drafted_total += outcome.drafted as u64;
                                        active.accepted_total += outcome.accepted as u64;
                                        if active.lookup_step {
                                            stats.lookup_accepted_tokens += outcome.accepted as u64;
                                        }
                                        let step_ms =
                                            (step_clock().duration_since(done.started_at).as_secs_f64() * 1000.0)
                                                .max(1e-3);
                                        if outcome.drafted == 0 {
                                            pace.shared(step_ms);
                                        } else {
                                            pace.round(step_ms);
                                            pace.took(lane, None, outcome.committed.len());
                                        }
                                        for &tok in &outcome.committed {
                                            active.lookup.push(tok);
                                        }
                                        active.history.extend_from_slice(&outcome.committed);
                                        for &tok in &outcome.committed {
                                            active.emitted_tokens.push(tok);
                                            active.last_token = Some(tok);
                                            (active.job.out)(LaneOut::Token(tok));
                                        }
                                        active.steps.report(
                                            active.emitted_tokens.len() as u64,
                                            active.drafted_total,
                                            active.accepted_total,
                                            &mut active.job.out,
                                        );
                                        if outcome.hit_eos
                                            || active.emitted_tokens.len() >= active.max_tokens()
                                            || active.committed_pos + 1 >= cfg.max_ctx
                                        {
                                            active.hit_eos = outcome.hit_eos;
                                            active.finished = true;
                                        }
                                    }
                                    Err(e) => {
                                        active.lane_error = Some(e);
                                        active.finished = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // TODO(proof #1217): successful drain leaves no physical or logical work. On failure,
        // break peer waits before joining the pumps and discarding their pending commands.
        if wave_pack {
            if fatal.is_some() {
                for ring in rings { ring.abort(); }
            } else {
                debug_assert_eq!((decode_waves_in_flight.depth(), in_flight_total, pending_compute.len()), (0, 0, 0));
            }
        }
        // Drop stage senders so all N pump threads finish cleanly.
        drop(stage_txs);
        for h in pump_handles {
            let _ = crate::threads::wait(h);
        }
        match fatal {
            Some(e) => {
                for mut job in followers.remaining() {
                    fail_job(&mut job, e.clone());
                }
                if let Some((mut job, _)) = pending_vision_job.take() {
                    (job.out)(LaneOut::Done(Box::new(LaneDone {
                        report: Err(e.clone()),
                        vision: None,
                        prefix: None,
                        host_tier: None,
                    })));
                }
                Err(e)
            }
            None => Ok(()),
        }
    });

    let free = vec![LaneView { state: "free", ..LaneView::default() }; cfg.max_lanes];
    feed.lanes(&free);

    if let Err(err) = run_res {
        prefix.mark_all_dirty();
        let close_res = cluster.close_all();
        for mut active in lanes.into_iter().flatten() {
            (active.job.out)(LaneOut::Done(Box::new(LaneDone {
                report: Err(err.clone()),
                vision: None,
                prefix: None,
                host_tier: None,
            })));
        }
        return Err(match close_res {
            Ok(()) => err,
            Err(ce) => format!("{err} (cluster teardown: {ce})"),
        });
    }

    Ok(stats)
}

/// Drives a single [`LaneJob`] through the overlapping pipeline while preserving per-lane
/// [`PrefixTracker`] state across consecutive requests (used by single-lane HTTP & CLI paths).
pub fn serve_single_with_prefix(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    job: LaneJob,
    prefix: &mut PrefixTracker,
) -> Result<ScheduleStats, String> {
    let mut pace = LanePace::new(cfg.max_lanes);
    serve_single_with_prefix_and_pace(cluster, drafter, cfg, job, prefix, &mut pace)
}

/// Like [`serve_single_with_prefix`], persisting the shared [`LanePace`] state across requests.
pub(crate) fn serve_single_with_prefix_and_pace(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    job: LaneJob,
    prefix: &mut PrefixTracker,
    pace: &mut LanePace,
) -> Result<ScheduleStats, String> {
    serve_single_with_vision(cluster, drafter, cfg, job, prefix, pace, None)
}

/// Like [`serve_single_with_prefix_and_pace`], additionally passing an optional on-card vision
/// runtime for multimodal single-lane requests.
pub(crate) fn serve_single_with_vision(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    job: LaneJob,
    prefix: &mut PrefixTracker,
    pace: &mut LanePace,
    vision: Option<VisionRuntime<'_>>,
) -> Result<ScheduleStats, String> {
    let mut feed = StaticFeed { jobs: VecDeque::from(vec![job]) };
    serve_lane_feed_with_vision(cluster, drafter, cfg, &mut feed, prefix, pace, vision)
}

/// Drives all `N` card workers in [`CardCluster`] as a true overlapping pipeline over a fixed
/// batch of [`LaneJob`]s.
pub fn serve_pipelined(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    jobs: Vec<LaneJob>,
) -> Result<ScheduleStats, String> {
    if jobs.is_empty() {
        if !cluster.is_healthy() {
            return Err("NemoChonk scheduler: CardCluster is not healthy".into());
        }
        if cfg.max_lanes == 0 || cfg.tile_rows == 0 || cfg.max_ctx == 0 {
            return Err("NemoChonk scheduler: invalid zero max_lanes/tile_rows/max_ctx".into());
        }
        return Ok(ScheduleStats::default());
    }
    let mut feed = StaticFeed { jobs: VecDeque::from(jobs) };
    let mut prefix = PrefixTracker::new(cfg.max_lanes, cfg.tile_rows);
    serve_lane_feed_with_prefix(cluster, drafter, cfg, &mut feed, &mut prefix)
}

/// Convenience helper for K=0 scheduling (no drafter).
pub fn serve_pipelined_k0(
    cluster: &mut CardCluster,
    cfg: SchedulerConfig,
    jobs: Vec<LaneJob>,
) -> Result<ScheduleStats, String> {
    serve_pipelined(cluster, &mut NullDrafter, cfg, jobs)
}

/// Dynamic [`LaneFeed`] adapter for the HTTP server (`GenEngine::serve_lanes`), admitting
/// newly arriving requests into free lanes while existing users stay active across all `N`
/// card stages, and publishing live `/slots` state through `feed.lanes(...)`.
pub fn serve_lane_feed(
    cluster: &mut CardCluster,
    drafter: &mut dyn NemoDrafter,
    cfg: SchedulerConfig,
    feed: &mut dyn LaneFeed,
) -> Result<(), String> {
    let mut prefix = PrefixTracker::new(cfg.max_lanes, cfg.tile_rows);
    serve_lane_feed_with_prefix(cluster, drafter, cfg, feed, &mut prefix).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::block::BoundaryBytes;
    use crate::engine::nemochonk::cards::pci::parse_pci_list;
    use crate::engine::nemochonk::cards::transport::{
        CardMemoryIo, CardRank, CardSpan, HostMemoryTransport, SingleCardTransport, TransportKind,
        HBM_BASE, HBM_GUARD_BYTES,
    };
    use crate::engine::nemochonk::cards::worker::{
        build_chain_rings, read_open_spec, serve_card_worker, CardStageBackend, NoBreak, StepOutput, TileBreak,
        WorkerHandle, WorkerOpenSpec,
    };
    use crate::engine::nemochonk::runtime::drafter::{
        BuiltInMtpDrafter, MtpBlockRunner, DEFAULT_MTP_DEPTH,
    };
    use crate::card_meter::Counted;
    use crate::engine::multi_card::telemetry::ReportedFeed;
    use crate::engine::{direct_close::Teardown, GenParams};
    use crate::live_report::{LiveReporter, ProfileHandle};
    use std::os::unix::net::UnixStream;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// Deterministic multi-card stage backend that simulates per-lane sequence state across N cards
    /// and verifies rollback consistency.
    struct SimStage {
        rank: usize,
        world_size: usize,
        row_bytes: usize,
        rx_buf: Arc<Mutex<Vec<u8>>>,
        tx_buf: Arc<Mutex<Vec<u8>>>,
        lane_pos: Vec<u64>,
        stage_delay: Duration,
        in_tile: bool,
        /// Steps this cluster ran while a tile was half done.
        steps_in_tiles: Arc<AtomicUsize>,
        live: LiveReporter,
    }

    struct SimIo {
        rx_buf: Arc<Mutex<Vec<u8>>>,
        tx_buf: Arc<Mutex<Vec<u8>>>,
    }

    impl CardMemoryIo for SimIo {
        fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
            let b = self.tx_buf.lock().unwrap();
            dst_host.copy_from_slice(&b[src.offset as usize..src.offset as usize + src.bytes as usize]);
            Ok(())
        }
        fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
            let mut b = self.rx_buf.lock().unwrap();
            b[dst.offset as usize..dst.offset as usize + dst.bytes as usize].copy_from_slice(src_host);
            Ok(())
        }
    }

    impl SimStage {
        fn stage_transform(rank: usize, val: i32, pos: u64) -> i32 {
            val.wrapping_add((rank as i32 + 1) * 3).wrapping_add((pos as i32) & 0x1f) & 0x7fff
        }
        /// Where the borders of steps begin in both buffers, behind those of tiles.
        fn step_at(&self) -> usize {
            self.rx_buf.lock().unwrap().len() / 2
        }
    }

    impl CardStageBackend for SimStage {
        fn hbm_used_bytes(&self) -> u64 {
            64 << 30
        }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            let at = self.step_at() as u64;
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096 + at, 0, at, (rows as usize * self.row_bytes) as u64)
        }
        fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            let at = self.step_at() as u64;
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20) + at, 1, at, (rows as usize * self.row_bytes) as u64)
        }
        fn exec_step(
            &mut self,
            input_tokens: &[i32],
            slices: &[LaneStepSlice],
            _snapshot: bool,
        ) -> Result<Vec<i32>, String> {
            // A step takes an eighth of a tile's time.
            if !self.stage_delay.is_zero() {
                std::thread::sleep(self.stage_delay / 8);
            }
            if self.in_tile {
                self.steps_in_tiles.fetch_add(1, Ordering::Relaxed);
            }
            self.live.note_counts(true, Counted { secs: 0.01, read: 1e9 * (self.rank + 1) as f64, written: 0.0, steps: 1, tiles: 0 });
            let s = slices[0];
            let rows = s.row_count as usize;
            let mut out = Vec::new();
            for r in 0..rows {
                let off = self.step_at() + r * self.row_bytes;
                let pos = s.start_pos + r as u64;
                let inp = if self.rank == 0 {
                    input_tokens[r]
                } else {
                    let rx = self.rx_buf.lock().unwrap();
                    i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                };
                let v = Self::stage_transform(self.rank, inp, pos);
                {
                    let mut tx = self.tx_buf.lock().unwrap();
                    tx[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                if self.rank + 1 == self.world_size {
                    out.push(v);
                }
            }
            self.lane_pos[s.lane] = s.start_pos + rows as u64;
            Ok(out)
        }
        fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
            Ok(self.exec_tile_with_breaks(input_tokens, tile, false, &mut NoBreak)?.0)
        }
        fn exec_tile_with_breaks(
            &mut self,
            input_tokens: &[i32],
            tile: TileArgs,
            _want_logits: bool,
            between: &mut dyn TileBreak<Self>,
        ) -> Result<(Option<i32>, Vec<f32>), String> {
            let rows = tile.active_rows as usize;
            self.live.note_counts(false, Counted { secs: 0.02, read: 2e9, written: 0.0, steps: 0, tiles: 1 });
            let mut last = 0i32;
            for r in 0..rows {
                if r % 16 == 0 {
                    std::thread::sleep(self.stage_delay * 16 / rows.max(16) as u32);
                    self.in_tile = true;
                    let done = if between.wanted() { between.run_waiting(self) } else { Ok(()) };
                    self.in_tile = false;
                    done?;
                }
                let off = r * self.row_bytes;
                let pos = tile.start_pos + r as u64;
                let inp = if self.rank == 0 {
                    input_tokens[r]
                } else {
                    let rx = self.rx_buf.lock().unwrap();
                    i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                };
                let v = Self::stage_transform(self.rank, inp, pos);
                {
                    let mut tx = self.tx_buf.lock().unwrap();
                    tx[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                last = v;
            }
            self.lane_pos[tile.lane] = tile.start_pos + rows as u64;
            Ok(((self.rank + 1 == self.world_size).then_some(last), Vec::new()))
        }
        fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
            self.lane_pos[lane] = 0;
            Ok(())
        }
        fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
            self.lane_pos[lane] = accepted_pos;
            Ok(())
        }
        fn live(&self) -> Option<&LiveReporter> {
            Some(&self.live)
        }
        fn drain_and_close(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    fn make_cluster(pcis: &str, lanes: usize, delay: Duration) -> CardCluster {
        make_counting_cluster(pcis, lanes, delay).0
    }

    /// The cluster, and its count of steps that ran in the middle of a tile.
    fn make_counting_cluster(
        pcis: &str,
        lanes: usize,
        delay: Duration,
    ) -> (CardCluster, Arc<AtomicUsize>) {
        let (cluster, steps, _) = make_reported_cluster(pcis, lanes, delay);
        (cluster, steps)
    }

    /// The same with the live record of each card.
    fn make_reported_cluster(
        pcis: &str,
        lanes: usize,
        delay: Duration,
    ) -> (CardCluster, Arc<AtomicUsize>, Vec<ProfileHandle>) {
        let mut records = Vec::new();
        let steps_in_tiles = Arc::new(AtomicUsize::new(0));
        let addrs = parse_pci_list(pcis).unwrap();
        let n = addrs.len();
        let row_bytes = 256usize; // compact for fast unit test
        let max_slot = row_bytes * 128;
        let (mut rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
        let (step_rings, step_per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
        rings.extend(step_rings);
        let mut launched = Vec::with_capacity(n);

        for (rank, (((tx_map, rx_map), (step_tx, step_rx)), pci)) in
            per_rank.into_iter().zip(step_per_rank).zip(addrs).enumerate()
        {
            let steps_in_tiles = Arc::clone(&steps_in_tiles);
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank,
                world_size: n,
                pci: pci.clone(),
                accel_index: rank as u32,
                module_id: Some(rank as u8),
                block_start: rank * 23,
                block_end: (rank + 1) * 23,
                has_embedding: rank == 0,
                has_vision: false,
                has_final_head: rank + 1 == n,
                has_drafter: rank + 1 == n,
                max_ctx: 4096,
                lanes,
                max_step_rows: 4,
                tile_rows: 16,
                border_token_bytes: row_bytes as u64,
                planned_hbm_bytes: 64 << 30,
                transport_kind: if n == 1 { TransportKind::SingleCard } else { TransportKind::HostMemory },
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: max_slot,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let live = LiveReporter::in_memory("test", "0", "sim");
            records.push(live.profile_handle());
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let rx_buf = Arc::new(Mutex::new(vec![0u8; 2 * max_slot]));
                let tx_buf = Arc::new(Mutex::new(vec![0u8; 2 * max_slot]));
                let io = SimIo { rx_buf: Arc::clone(&rx_buf), tx_buf: Arc::clone(&tx_buf) };
                let backend = SimStage {
                    rank,
                    world_size: n,
                    row_bytes,
                    rx_buf,
                    tx_buf,
                    lane_pos: vec![0; lanes],
                    stage_delay: delay,
                    in_tile: false,
                    steps_in_tiles,
                    live,
                };
                let tag = open.live_tag("sched");
                if n == 1 {
                    serve_card_worker(&mut child_sock, &open, &tag, backend, SingleCardTransport::new())
                } else {
                    let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(5), io, tx_map, rx_map)
                        .with_step_rings(step_tx, step_rx);
                    serve_card_worker(&mut child_sock, &open, &tag, backend, t)
                }
            });
            launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
        }
        let cluster =
            CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap();
        (cluster, steps_in_tiles, records)
    }

    fn make_job(
        id: u64,
        prompt: Vec<i32>,
        max_tokens: usize,
        cancel: Arc<AtomicBool>,
        cancel_after_tokens: Option<usize>,
        collected: Arc<Mutex<Vec<i32>>>,
        done_err: Arc<Mutex<Option<String>>>,
    ) -> LaneJob {
        let c_flag = Arc::clone(&cancel);
        LaneJob {
            id,
            prompt,
            params: GenParams { max_new: max_tokens as u64, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel,
            out: Box::new(move |ev| match ev {
                LaneOut::Token(t) => {
                    let mut v = collected.lock().unwrap();
                    v.push(t);
                    if let Some(n) = cancel_after_tokens {
                        if v.len() >= n {
                            c_flag.store(true, Ordering::Relaxed);
                        }
                    }
                }
                LaneOut::Done(d) => {
                    if let Err(e) = d.report {
                        *done_err.lock().unwrap() = Some(e);
                    }
                }
                _ => {}
            }),
        }
    }

    #[test]
    fn four_users_fill_all_four_stages_with_long_prompt_beside_short_replies_and_cancel() {
        let mut cluster = make_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 4, Duration::from_micros(200));
        let cfg = SchedulerConfig::for_cluster(4, 4096, 16, 4);

        let out: Vec<_> = (0..4).map(|_| Arc::new(Mutex::new(Vec::<i32>::new()))).collect();
        let errs: Vec<_> = (0..4).map(|_| Arc::new(Mutex::new(None::<String>))).collect();

        let jobs = vec![
            make_job(0, (1..=128).collect(), 6, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out[0]), Arc::clone(&errs[0])),
            make_job(1, vec![10, 20, 30, 40], 8, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out[1]), Arc::clone(&errs[1])),
            make_job(2, vec![5, 6, 7, 8, 9], 20, Arc::new(AtomicBool::new(false)), Some(2), Arc::clone(&out[2]), Arc::clone(&errs[2])),
            make_job(3, vec![70, 80, 90], 8, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out[3]), Arc::clone(&errs[3])),
        ];

        let stats = serve_pipelined_k0(&mut cluster, cfg, jobs).unwrap();
        // Up to 4 tiles and, counted apart, up to 4 steps.
        assert!((4..=8).contains(&stats.peak_pipeline_depth), "expected all 4 cards busy concurrently: {stats:?}");
        assert_eq!(out[0].lock().unwrap().len(), 6);
        assert_eq!(out[1].lock().unwrap().len(), 8);
        assert_eq!(out[2].lock().unwrap().len(), 2);
        assert!(errs[2].lock().unwrap().is_none(), "a cancelled reply is no fault");
        assert_eq!(out[3].lock().unwrap().len(), 8);
        assert!(errs[0].lock().unwrap().is_none());
        assert!(errs[1].lock().unwrap().is_none());
        assert!(errs[3].lock().unwrap().is_none());
        cluster.close_all().unwrap();
    }

    #[test]
    fn four_cards_report_one_request_and_what_they_counted() {
        // (the four cards take 8 ms for a step, far more than a busy machine keeps the scheduler from it)
        let (mut cluster, _, cards) =
            make_reported_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 2, Duration::from_millis(16));
        let cfg = SchedulerConfig::for_cluster(2, 4096, 16, 4);
        let live = Arc::clone(&cluster.live);
        let shown = live.profile_handle();
        let run = |cluster: &mut CardCluster, jobs: Vec<LaneJob>| {
            let mut feed = StaticFeed { jobs: VecDeque::from(jobs) };
            let mut feed = ReportedFeed::new(&mut feed, Arc::clone(&live), "test");
            serve_lane_feed(cluster, &mut NullDrafter, cfg, &mut feed).unwrap();
        };
        let (out, err) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None)));
        let go = || Arc::new(AtomicBool::new(false));
        run(&mut cluster, vec![make_job(0, (1..=40).collect(), 30, go(), None, out.clone(), err.clone())]);
        assert_eq!((out.lock().unwrap().len(), err.lock().unwrap().take()), (30, None));

        // the whole request: 29 steps behind the first token, and what all four cards moved for them
        let sum = shown.request_summary().unwrap();
        assert_eq!((sum.prompt_tokens, sum.gen_tokens, sum.launches, sum.phase.as_str()), (Some(40), 30, 29, "idle"));
        let v = crate::json::parse_json(&shown.final_snapshot().unwrap()).unwrap();
        let f = |v: &crate::json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap();
        assert_eq!(f(&v, "window_steps"), 29.0);
        let hbm = v.get("hbm").unwrap();
        assert_eq!((f(hbm, "cards"), f(hbm, "gbps"), f(hbm, "gb_per_step")), (4.0, 1000.0, 10.0));
        let prompt = v.get("prefill").unwrap();
        assert_eq!((f(prompt, "launches"), f(prompt, "gb"), f(prompt, "gbps")), (3.0, 24.0, 400.0));
        let split = v.get("split_ms").unwrap();
        let parts = ["verify", "drafts", "readout", "other"].map(|p| f(split, p));
        // the wait for the cards is told from the scheduler's own work
        assert!(parts[0] > 0.5 * f(&v, "step_ms") && parts[1] == 0.0, "{parts:?} of {}", f(&v, "step_ms"));
        assert!((parts.iter().sum::<f64>() - f(&v, "step_ms")).abs() < 0.01);

        // and each card's own record (a step tells what the one before it was worth)
        for card in &cards {
            let sum = card.request_summary().unwrap();
            assert_eq!((sum.prompt_tokens, sum.gen_tokens, sum.launches, sum.phase.as_str()), (Some(40), 29, 29, "idle"));
        }

        // two at once, one of which its client leaves: the report ends with the last of them
        let (b, e) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None)));
        run(&mut cluster, vec![
            make_job(1, vec![1, 2, 3], 20, go(), None, out.clone(), err.clone()),
            make_job(2, vec![4, 5, 6, 7], 40, go(), Some(4), b, e),
        ]);
        for record in cards.iter().chain([&shown]) {
            assert_eq!(record.request_summary().unwrap().phase, "idle");
        }
        cluster.close_all().unwrap();
    }

    #[test]
    fn mtp_3deep_on_four_cards_matches_k0_token_for_token() {
        struct ChainMtpRunner {
            world_size: usize,
            flip: usize,
        }
        impl MtpBlockRunner for ChainMtpRunner {
            fn step_mtp(&mut self, _lane: usize, pos: u64, prev_token: i32) -> Result<i32, String> {
                let mut v = prev_token;
                for r in 0..self.world_size {
                    v = SimStage::stage_transform(r, v, pos);
                }
                self.flip += 1;
                Ok(if self.flip % 3 == 0 { v + 5 } else { v })
            }
            fn set_cursor(&mut self, _lane: usize, _pos: u64) -> Result<(), String> {
                Ok(())
            }
            fn reset_lane(&mut self, _lane: usize) -> Result<(), String> {
                Ok(())
            }
        }

        let prompt = vec![11, 22, 33, 44, 55];
        let cfg = SchedulerConfig::for_cluster(2, 4096, 16, 4);

        let mut c0 = make_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 2, Duration::ZERO);
        let out_k0 = Arc::new(Mutex::new(Vec::new()));
        let err_k0 = Arc::new(Mutex::new(None));
        let j0 = make_job(1, prompt.clone(), 16, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out_k0), Arc::clone(&err_k0));
        serve_pipelined_k0(&mut c0, cfg, vec![j0]).unwrap();
        c0.close_all().unwrap();

        let mut c1 = make_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 2, Duration::ZERO);
        let out_mtp = Arc::new(Mutex::new(Vec::new()));
        let err_mtp = Arc::new(Mutex::new(None));
        let j1 = make_job(2, prompt, 16, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out_mtp), Arc::clone(&err_mtp));
        let mut mtp = BuiltInMtpDrafter::new(
            DEFAULT_MTP_DEPTH,
            2,
            BoundaryBytes::default(),
            ChainMtpRunner { world_size: 4, flip: 0 },
        )
        .unwrap();
        serve_pipelined(&mut c1, &mut mtp, cfg, vec![j1]).unwrap();
        c1.close_all().unwrap();

        assert_eq!(*out_mtp.lock().unwrap(), *out_k0.lock().unwrap());
        assert_eq!(out_mtp.lock().unwrap().len(), 16);
    }

    /// Stateful multi-card mock producing full FP32 logit rows from exact per-lane token history
    /// so seeded sampling, penalties, logit bias, logprobs, NaN rejection, and multi-turn prefix
    /// reuse are verified end-to-end across stages.
    struct LogitsStage {
        rank: usize,
        world_size: usize,
        vocab: usize,
        row_bytes: usize,
        rx_buf: Arc<Mutex<Vec<u8>>>,
        tx_buf: Arc<Mutex<Vec<u8>>>,
        lane_state: Vec<Vec<i32>>,
        inject_nan_on_lane: Option<usize>,
        /// Answers with lists, and counts here; otherwise whole rows.
        lists: Option<Arc<ListCounts>>,
        /// The BF16 rows of each lane's last step.
        kept: Vec<Vec<u16>>,
    }

    #[derive(Default)]
    struct ListCounts {
        steps: AtomicUsize,
        reads: AtomicUsize,
    }

    impl LogitsStage {
        fn logits_for_history(&self, hist: &[i32], nan: bool) -> (i32, Vec<f32>) {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &t in hist {
                h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
            }
            // Now and then the best scores crowd into one lane of the card's vector, where a
            // list of the row does not hold them all.
            let crowded = self.vocab >= 1024 && h % 3 == 0;
            let mut row = Vec::with_capacity(self.vocab);
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for id in 0..self.vocab {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let mut v = ((h >> 33) % 700) as f32 / 100.0 - 3.5 + (id as f32) * 1e-3;
                if crowded && id % 64 == 5 {
                    v += 8.0;
                }
                if v > best_v {
                    best_v = v;
                    best = id;
                }
                row.push(v);
            }
            if nan && !row.is_empty() {
                row[0] = f32::NAN;
            }
            (best as i32, row)
        }
    }

    impl CardStageBackend for LogitsStage {
        fn hbm_used_bytes(&self) -> u64 {
            16 << 30
        }
        fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
            CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
        }
        fn exec_step(&mut self, input_tokens: &[i32], slices: &[LaneStepSlice], _snap: bool) -> Result<Vec<i32>, String> {
            Ok(self.exec_step_with_logits(input_tokens, slices, false, false)?.0)
        }
        fn exec_step_with_logits(
            &mut self,
            input_tokens: &[i32],
            slices: &[LaneStepSlice],
            _snap: bool,
            want_logits: bool,
        ) -> Result<(Vec<i32>, Vec<f32>), String> {
            let s = slices[0];
            let rows = s.row_count as usize;
            let mut tokens = Vec::new();
            let mut logits = Vec::new();
            for r in 0..rows {
                let off = r * self.row_bytes;
                let tok = if self.rank == 0 {
                    input_tokens[r]
                } else {
                    let rx = self.rx_buf.lock().unwrap();
                    i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                };
                {
                    let mut tx = self.tx_buf.lock().unwrap();
                    tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                }
                let pos = (s.start_pos + r as u64) as usize;
                self.lane_state[s.lane].truncate(pos);
                self.lane_state[s.lane].push(tok);
                if self.rank + 1 == self.world_size {
                    let nan = self.inject_nan_on_lane == Some(s.lane);
                    let (best, row) = self.logits_for_history(&self.lane_state[s.lane], nan);
                    tokens.push(best);
                    if want_logits {
                        logits.extend_from_slice(&row);
                    }
                }
            }
            Ok((tokens, logits))
        }
        fn exec_step_scored(
            &mut self,
            input_tokens: &[i32],
            slices: &[LaneStepSlice],
            snap: bool,
            scores: Scores,
        ) -> Result<StepOutput, String> {
            let (tokens, logits_f32) =
                self.exec_step_with_logits(input_tokens, slices, snap, scores != Scores::None)?;
            let Some(counts) = self.lists.clone().filter(|_| scores == Scores::Lists && !logits_f32.is_empty()) else {
                return Ok(StepOutput { tokens, logits_f32, lists: Vec::new() });
            };
            counts.steps.fetch_add(1, Ordering::Relaxed);
            let rows = checked_f32_to_bf16(&logits_f32)?;
            let lists = rows.chunks(self.vocab).flat_map(direct_row_list::list_of).collect();
            self.kept[slices[0].lane] = rows;
            Ok(StepOutput { tokens, logits_f32: Vec::new(), lists })
        }
        fn read_scores(&mut self, lane: usize, first: u32, rows: u32) -> Result<Vec<u16>, String> {
            let counts = self.lists.as_ref().ok_or("no lists here")?;
            counts.reads.fetch_add(1, Ordering::Relaxed);
            let at = first as usize * self.vocab..(first + rows) as usize * self.vocab;
            self.kept[lane].get(at).map(<[u16]>::to_vec).ok_or_else(|| "rows not kept".into())
        }
        fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
            Ok(self.exec_tile_with_logits(input_tokens, tile, false)?.0)
        }
        fn exec_tile_with_logits(
            &mut self,
            input_tokens: &[i32],
            tile: TileArgs,
            want_logits: bool,
        ) -> Result<(Option<i32>, Vec<f32>), String> {
            let rows = tile.active_rows as usize;
            for r in 0..rows {
                let off = r * self.row_bytes;
                let tok = if self.rank == 0 {
                    input_tokens[r]
                } else {
                    let rx = self.rx_buf.lock().unwrap();
                    i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                };
                {
                    let mut tx = self.tx_buf.lock().unwrap();
                    tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                }
                let pos = (tile.start_pos + r as u64) as usize;
                self.lane_state[tile.lane].truncate(pos);
                self.lane_state[tile.lane].push(tok);
            }
            if self.rank + 1 == self.world_size {
                let nan = self.inject_nan_on_lane == Some(tile.lane);
                let (best, row) = self.logits_for_history(&self.lane_state[tile.lane], nan);
                Ok((Some(best), if want_logits { row } else { Vec::new() }))
            } else {
                Ok((None, Vec::new()))
            }
        }
        fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
            self.lane_state[lane].clear();
            Ok(())
        }
        fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
            self.lane_state[lane].truncate(accepted_pos as usize);
            Ok(())
        }
        fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
            self.lane_state[lane].truncate(pos as usize);
            Ok(())
        }
        fn drain_and_close(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    fn make_logits_cluster(
        pcis: &str,
        lanes: usize,
        vocab: usize,
        inject_nan_on_lane: Option<usize>,
    ) -> CardCluster {
        make_scored_cluster(pcis, lanes, vocab, inject_nan_on_lane, None)
    }

    fn make_scored_cluster(
        pcis: &str,
        lanes: usize,
        vocab: usize,
        inject_nan_on_lane: Option<usize>,
        lists: Option<Arc<ListCounts>>,
    ) -> CardCluster {
        let addrs = parse_pci_list(pcis).unwrap();
        let n = addrs.len();
        let row_bytes = 256usize;
        let max_slot = row_bytes * 64;
        let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
        let mut launched = Vec::with_capacity(n);

        for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank,
                world_size: n,
                pci: pci.clone(),
                accel_index: rank as u32,
                module_id: Some(rank as u8),
                block_start: rank * 10,
                block_end: (rank + 1) * 10,
                has_embedding: rank == 0,
                has_vision: false,
                has_final_head: rank + 1 == n,
                has_drafter: false,
                max_ctx: 4096,
                lanes,
                max_step_rows: 4,
                tile_rows: 16,
                border_token_bytes: row_bytes as u64,
                planned_hbm_bytes: 16 << 30,
                transport_kind: if n == 1 { TransportKind::SingleCard } else { TransportKind::HostMemory },
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: max_slot,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let lists = lists.clone();
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let rx_buf = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let tx_buf = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let io = SimIo { rx_buf: Arc::clone(&rx_buf), tx_buf: Arc::clone(&tx_buf) };
                let backend = LogitsStage {
                    lists,
                    kept: vec![Vec::new(); lanes],
                    rank,
                    world_size: n,
                    vocab,
                    row_bytes,
                    rx_buf,
                    tx_buf,
                    lane_state: vec![Vec::new(); lanes],
                    inject_nan_on_lane,
                };
                let tag = open.live_tag("logits");
                if n == 1 {
                    serve_card_worker(&mut child_sock, &open, &tag, backend, SingleCardTransport::new())
                } else {
                    let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(5), io, tx_map, rx_map);
                    serve_card_worker(&mut child_sock, &open, &tag, backend, t)
                }
            });
            launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
        }
        CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap()
    }

    /// Picks from the card's lists, with the rows read only where a list does not decide, give the
    /// tokens of whole rows: with and without drafts, and with penalties.
    #[test]
    fn lists_of_a_step_give_the_tokens_of_its_whole_rows() {
        use crate::sampler_penalty::Penalties;
        const VOCAB: usize = 1024;
        const NEW: usize = 40;
        /// Drafts the token the lane will write, and every fourth time another one.
        struct Foreseen {
            written: Vec<Vec<i32>>,
            prompt: usize,
            calls: usize,
        }
        impl MtpBlockRunner for Foreseen {
            fn step_mtp(&mut self, lane: usize, pos: u64, prev: i32) -> Result<i32, String> {
                self.calls += 1;
                let next = self.written[lane].get(pos as usize + 1 - self.prompt).copied().unwrap_or(prev);
                Ok(if self.calls % 4 == 0 { (next + 1) % VOCAB as i32 } else { next })
            }
            fn set_cursor(&mut self, _lane: usize, _pos: u64) -> Result<(), String> {
                Ok(())
            }
            fn reset_lane(&mut self, _lane: usize) -> Result<(), String> {
                Ok(())
            }
        }
        let prompt = vec![3, 4, 5, 6];
        let run = |lists: Option<Arc<ListCounts>>, foreseen: Option<Vec<Vec<i32>>>| -> (Vec<Vec<i32>>, PickStats) {
            let mut c = make_scored_cluster("43:00.0,44:00.0", 5, VOCAB, None, lists);
            let mut cfg = SchedulerConfig::for_cluster(5, 4096, 16, 2);
            cfg.vocab_size = VOCAB;
            let mut kept = Vec::new();
            let mut jobs = Vec::new();
            for lane in 0..5u64 {
                let (out, err) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None)));
                let mut first = prompt.clone();
                first[0] += lane as i32;
                let mut job = make_job(lane, first, NEW, Arc::new(AtomicBool::new(false)), None, Arc::clone(&out), Arc::clone(&err));
                job.params.temperature = [1.0, 0.8, 0.0, 1.0, 1.0][lane as usize];
                job.params.top_k = [64, 20, 0, 0, 0][lane as usize];
                // (the everyday settings: no top-k, a small min-p)
                job.params.min_p = [0.0, 0.0, 0.0, 0.005, 0.005][lane as usize];
                job.params.seed = 7 + lane;
                if ![0, 3].contains(&lane) {
                    job.params.penalties = Penalties { presence: 0.5, ..Penalties::for_vocab(VOCAB as u64) };
                }
                jobs.push(job);
                kept.push((out, err));
            }
            let stats = match foreseen {
                None => serve_pipelined_k0(&mut c, cfg, jobs).unwrap(),
                Some(written) => {
                    let runner = Foreseen { written, prompt: prompt.len(), calls: 0 };
                    let mut mtp = BuiltInMtpDrafter::new(DEFAULT_MTP_DEPTH, 5, BoundaryBytes::default(), runner).unwrap();
                    serve_pipelined(&mut c, &mut mtp, cfg, jobs).unwrap()
                }
            };
            c.close_all().unwrap();
            let tokens = kept
                .iter()
                .map(|(out, err)| {
                    assert_eq!(*err.lock().unwrap(), None);
                    out.lock().unwrap().clone()
                })
                .collect();
            (tokens, stats.picks)
        };
        let (whole, picks) = run(None, None);
        assert!(whole.iter().all(|t| t.len() == NEW));
        // (without lists the cluster answers with whole rows)
        assert_eq!((picks.listed_steps, picks.read_rows), (0, 0));
        assert!(picks.whole_rows > 0);
        let seen = |c: &ListCounts| (c.steps.load(Ordering::Relaxed), c.reads.load(Ordering::Relaxed));

        let plain = Arc::new(ListCounts::default());
        let (tokens, picks) = run(Some(Arc::clone(&plain)), None);
        assert_eq!(tokens, whole);
        let (steps, reads) = seen(&plain);
        assert!(reads > 0 && reads < steps, "{reads} reads in {steps} steps");
        assert_eq!((picks.listed_steps, picks.undecided_steps, picks.whole_rows), (steps as u64, reads as u64, 0));

        let drafted = Arc::new(ListCounts::default());
        let (tokens, picks) = run(Some(Arc::clone(&drafted)), Some(whole.clone()));
        assert_eq!(tokens, whole);
        let (fewer, reads) = seen(&drafted);
        assert!(fewer < steps, "drafts were taken: {fewer} steps against {steps}");
        assert!(reads > 0, "no step with drafts needed its rows");
        assert!(picks.listed_rows > picks.listed_steps && picks.read_rows >= picks.undecided_steps);
    }

    #[test]
    fn host_sampling_penalties_logprobs_nonfinite_and_prefix_reuse_work_across_cards() {
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};
        let vocab = 16usize;
        let mut cfg = SchedulerConfig::for_cluster(2, 4096, 8, 2);
        cfg.vocab_size = vocab;
        cfg.eos_id = Some(2);

        // 1. Seeded sampling determinism + logprobs + logit bias ban.
        let run_sample = |seed: u64, ban: Option<i32>| -> (Vec<i32>, usize) {
            let mut c = make_logits_cluster("43:00.0,44:00.0", 1, vocab, None);
            let tap = crate::logprobs::LogprobTap::new(3);
            let mut params = GenParams {
                max_new: 10,
                temperature: 0.9,
                top_p: 0.95,
                top_k: 4,
                seed,
                stop_on_eos: false,
                logprobs: Some(tap.clone()),
                ..GenParams::default()
            };
            if let Some(b) = ban {
                params.penalties = Penalties {
                    presence: 1.5,
                    bias: TokenMask::new(vec![(b as u32, Bias::Ban)]),
                    ..Penalties::for_vocab(vocab as u64)
                };
            }
            let toks = Arc::new(Mutex::new(Vec::new()));
            let rep = Arc::new(Mutex::new(None::<Result<GenReport, String>>));
            let t_out = Arc::clone(&toks);
            let r_out = Arc::clone(&rep);
            let job = LaneJob {
                id: 1,
                prompt: vec![3, 4, 5, 6],
                params,
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| match ev {
                    LaneOut::Token(t) => t_out.lock().unwrap().push(t),
                    LaneOut::Done(d) => *r_out.lock().unwrap() = Some(d.report),
                    _ => {}
                }),
            };
            let mut single_cfg = cfg;
            single_cfg.max_lanes = 1;
            serve_pipelined_k0(&mut c, single_cfg, vec![job]).unwrap();
            c.close_all().unwrap();
            assert!(rep.lock().unwrap().as_ref().unwrap().is_ok());
            let lp_count = tap.queue.lock().unwrap().len();
            let out = toks.lock().unwrap().clone();
            (out, lp_count)
        };
        let (s1a, lp1) = run_sample(42, None);
        let (s1b, _) = run_sample(42, None);
        assert_eq!(s1a, s1b, "same seed must reproduce identical token sequence");
        assert_eq!(s1a.len(), 10);
        assert_eq!(lp1, 10);
        let banned = s1a[0];
        let (s_ban, _) = run_sample(42, Some(banned));
        assert!(!s_ban.contains(&banned), "banned token {banned} appeared in {s_ban:?}");

        // 2. Non-finite logit row fails only that lane cleanly without poisoning sibling lanes.
        let mut c_nan = make_logits_cluster("43:00.0,44:00.0", 2, vocab, Some(0));
        let err0 = Arc::new(Mutex::new(None::<String>));
        let ok1 = Arc::new(Mutex::new(Vec::<i32>::new()));
        let e0 = Arc::clone(&err0);
        let o1 = Arc::clone(&ok1);
        let j0 = LaneJob {
            id: 10,
            prompt: vec![3, 4, 5],
            params: GenParams { max_new: 4, temperature: 0.7, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *e0.lock().unwrap() = d.report.err();
                }
            }),
        };
        let j1 = LaneJob {
            id: 11,
            prompt: vec![7, 8, 9],
            params: GenParams { max_new: 4, temperature: 0.7, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Token(t) = ev {
                    o1.lock().unwrap().push(t);
                }
            }),
        };
        serve_pipelined_k0(&mut c_nan, cfg, vec![j0, j1]).unwrap();
        assert!(c_nan.is_healthy(), "single-lane nonfinite row must not poison cluster");
        assert!(err0.lock().unwrap().as_deref().unwrap_or("").contains("nonfinite"));
        assert_eq!(ok1.lock().unwrap().len(), 4);
        c_nan.close_all().unwrap();

        // 3. Multi-turn dynamic LaneFeed + live /slots views + exact prefix reuse vs fresh prefill!
        let prompt1 = vec![3, 4, 5, 6, 7];
        let mut c_reuse = make_logits_cluster("43:00.0,44:00.0", 1, vocab, None);
        let mut prefix = PrefixTracker::new(1, 8);
        let mut r_cfg = cfg;
        r_cfg.max_lanes = 1;
        let turn1_out = Arc::new(Mutex::new(Vec::<i32>::new()));
        let t1_c = Arc::clone(&turn1_out);
        let j_t1 = LaneJob {
            id: 21,
            prompt: prompt1.clone(),
            params: GenParams { max_new: 4, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Token(t) = ev {
                    t1_c.lock().unwrap().push(t);
                }
            }),
        };
        let mut feed1 = StaticFeed { jobs: VecDeque::from(vec![j_t1]) };
        serve_lane_feed_with_prefix(&mut c_reuse, &mut NullDrafter, r_cfg, &mut feed1, &mut prefix).unwrap();
        let t1_gen = turn1_out.lock().unwrap().clone();
        // READ-only checkpoint rule: only the 5 READ prompt tokens are retained (never written reply tokens).
        assert_eq!(prefix.stats().held_rows, 5);

        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&t1_gen);
        prompt2.extend_from_slice(&[10, 11, 12]);

        let cached_ev = Arc::new(Mutex::new(0u64));
        let turn2_out = Arc::new(Mutex::new(Vec::<i32>::new()));
        let views_seen = Arc::new(Mutex::new(Vec::<Vec<LaneView>>::new()));
        let ce = Arc::clone(&cached_ev);
        let t2_c = Arc::clone(&turn2_out);
        let j_t2 = LaneJob {
            id: 22,
            prompt: prompt2.clone(),
            params: GenParams { max_new: 5, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| match ev {
                LaneOut::PromptCached(n) => *ce.lock().unwrap() = n,
                LaneOut::Token(t) => t2_c.lock().unwrap().push(t),
                _ => {}
            }),
        };
        struct RecordingFeed {
            inner: StaticFeed,
            seen: Arc<Mutex<Vec<Vec<LaneView>>>>,
        }
        impl LaneFeed for RecordingFeed {
            fn head(&mut self, idle: bool) -> FeedHead {
                self.inner.head(idle)
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.inner.take()
            }
            fn lanes(&mut self, view: &[LaneView]) {
                self.seen.lock().unwrap().push(view.to_vec());
            }
        }
        let mut feed2 = RecordingFeed {
            inner: StaticFeed { jobs: VecDeque::from(vec![j_t2]) },
            seen: Arc::clone(&views_seen),
        };
        serve_lane_feed_with_prefix(&mut c_reuse, &mut NullDrafter, r_cfg, &mut feed2, &mut prefix).unwrap();
        c_reuse.close_all().unwrap();
        assert_eq!(*cached_ev.lock().unwrap(), 5, "turn 2 must resume strictly at Turn 1 READ prompt end (5)");
        assert_eq!(prefix.stats().hits, 1);
        assert_eq!(prefix.stats().reused_rows, 5);
        assert!(
            views_seen.lock().unwrap().iter().any(|v| v[0].state == "decode" && v[0].reused == 5),
            "expected live /slots decode view with reused=5"
        );

        let mut c_fresh = make_logits_cluster("43:00.0,44:00.0", 1, vocab, None);
        let fresh_out = Arc::new(Mutex::new(Vec::<i32>::new()));
        let fo = Arc::clone(&fresh_out);
        let j_fresh = LaneJob {
            id: 23,
            prompt: prompt2,
            params: GenParams { max_new: 5, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Token(t) = ev {
                    fo.lock().unwrap().push(t);
                }
            }),
        };
        serve_pipelined_k0(&mut c_fresh, r_cfg, vec![j_fresh]).unwrap();
        c_fresh.close_all().unwrap();
        assert_eq!(
            *turn2_out.lock().unwrap(),
            *fresh_out.lock().unwrap(),
            "prefix-reused turn 2 must match fresh prefill token-for-token"
        );
    }

    #[test]
    fn builtin_mtp_with_rollback_and_prefix_reuse_matches_fresh_k0() {
        /// Mock stage that tracks `pending_mtp_h_base` and `pending_mtp_h_rows` with the exact
        /// invariants checked by `DirectStageBackend::mtp_draft` and `rollback_lane`, and proposes
        /// partially matching drafts to exercise speculative rollback + prefix save/restore.
        struct MtpVerifyStage {
            vocab: usize,
            lane_tokens: Vec<Vec<i32>>,
            pending_base: Vec<u64>,
            pending_rows: Vec<usize>,
        }
        impl MtpVerifyStage {
            fn next_tok(&self, history: &[i32]) -> i32 {
                let sum: i64 = history
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| ((i as i64) + 3) * (t as i64 + 7))
                    .sum();
                ((sum.abs() as usize) % (self.vocab - 2) + 2) as i32
            }
        }
        impl CardStageBackend for MtpVerifyStage {
            fn hbm_used_bytes(&self) -> u64 {
                1 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * 256)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * 256)
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snapshot_for_rollback: bool,
            ) -> Result<Vec<i32>, String> {
                let mut out = Vec::new();
                let mut cursor = 0usize;
                for s in slices {
                    let rows = s.row_count as usize;
                    let base = self.pending_base[s.lane];
                    if s.start_pos >= base {
                        self.pending_rows[s.lane] = (s.start_pos - base) as usize;
                    } else {
                        self.pending_base[s.lane] = s.start_pos;
                        self.pending_rows[s.lane] = 0;
                    }
                    for r in 0..rows {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_tokens[s.lane].truncate(pos);
                        self.lane_tokens[s.lane].push(input_tokens[cursor + r]);
                        out.push(self.next_tok(&self.lane_tokens[s.lane]));
                    }
                    self.pending_rows[s.lane] += rows;
                    cursor += rows;
                }
                Ok(out)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                let rows = tile.active_rows as usize;
                let base = self.pending_base[tile.lane];
                if tile.start_pos >= base {
                    self.pending_rows[tile.lane] = (tile.start_pos - base) as usize;
                } else {
                    self.pending_base[tile.lane] = tile.start_pos;
                    self.pending_rows[tile.lane] = 0;
                }
                for r in 0..rows {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_tokens[tile.lane].truncate(pos);
                    self.lane_tokens[tile.lane].push(input_tokens[r]);
                }
                self.pending_rows[tile.lane] += rows;
                Ok(Some(self.next_tok(&self.lane_tokens[tile.lane])))
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                prime_tokens: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos_tokens: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    return Ok(Vec::new());
                }
                let base = self.pending_base[lane];
                let anchor_h_pos = anchor_pos - 1;
                if anchor_h_pos < base {
                    return Err(format!("anchor_h_pos {anchor_h_pos} < base {base}"));
                }
                let anchor_idx = (anchor_h_pos - base) as usize;
                if anchor_idx >= self.pending_rows[lane] {
                    return Err(format!(
                        "missing h for pos {anchor_h_pos}: base={base} avail={}",
                        self.pending_rows[lane]
                    ));
                }
                if prime_tokens.len() > anchor_idx {
                    return Err(format!(
                        "prime_tokens len {} > anchor_idx {anchor_idx}",
                        prime_tokens.len()
                    ));
                }
                // Match the first draft token and intentionally miss the second to force rollbacks.
                let mut sim = self.lane_tokens[lane][..anchor_pos as usize].to_vec();
                sim.push(anchor_token);
                let mut drafts = Vec::with_capacity(depth);
                for d in 0..depth {
                    let true_next = self.next_tok(&sim);
                    let pred = if d == 0 {
                        true_next
                    } else {
                        ((true_next + 1) % (self.vocab as i32 - 2)) + 2
                    };
                    drafts.push(pred);
                    sim.push(pred);
                }
                let drop_rows = (anchor_pos - base) as usize;
                self.pending_rows[lane] = self.pending_rows[lane].saturating_sub(drop_rows);
                self.pending_base[lane] = anchor_pos;
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_tokens[lane].clear();
                self.pending_base[lane] = 0;
                self.pending_rows[lane] = 0;
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(accepted_pos as usize);
                if accepted_pos >= self.pending_base[lane] {
                    self.pending_rows[lane] = (accepted_pos - self.pending_base[lane]) as usize;
                } else {
                    self.pending_base[lane] = accepted_pos;
                    self.pending_rows[lane] = 0;
                }
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(pos as usize);
                self.pending_base[lane] = pos;
                self.pending_rows[lane] = 0;
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let make_cluster = || -> CardCluster {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("51:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci: pci.clone(),
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: true,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 8,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = MtpVerifyStage {
                    vocab: 32,
                    lane_tokens: vec![Vec::new()],
                    pending_base: vec![0],
                    pending_rows: vec![0],
                };
                serve_card_worker(&mut child_sock, &open, "mtp-reuse", backend, SingleCardTransport::new())
            });
            CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap()
        };

        let prompt1 = vec![3, 4, 5, 6, 7, 8];
        let mut c_mtp = make_cluster();
        let mut prefix = PrefixTracker::new(1, 16);
        let mut cfg = SchedulerConfig::for_cluster(1, 4096, 16, 1).with_builtin_mtp(3, 0);
        cfg.vocab_size = 32;
        cfg.enable_prefix_reuse = true;

        let r1 = Arc::new(Mutex::new(None::<GenReport>));
        let r1c = Arc::clone(&r1);
        let j1 = LaneJob {
            id: 1,
            prompt: prompt1.clone(),
            params: GenParams { max_new: 7, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *r1c.lock().unwrap() = Some(d.report.unwrap());
                }
            }),
        };
        serve_single_with_prefix(&mut c_mtp, &mut NullDrafter, cfg, j1, &mut prefix).unwrap();
        let rep1 = r1.lock().unwrap().take().unwrap();
        assert!(rep1.drafted > 0 && rep1.draft_accepted > 0, "expected MTP drafts+accepts on turn 1");

        // Turn 2 extends turn 1's prompt + generated tokens so prefix reuse fires WITH built-in MTP-3!
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&rep1.generated_tokens);
        prompt2.extend_from_slice(&[11, 12, 13]);
        let r2 = Arc::new(Mutex::new(None::<GenReport>));
        let r2c = Arc::clone(&r2);
        let j2 = LaneJob {
            id: 2,
            prompt: prompt2.clone(),
            params: GenParams { max_new: 8, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *r2c.lock().unwrap() = Some(d.report.unwrap());
                }
            }),
        };
        serve_single_with_prefix(&mut c_mtp, &mut NullDrafter, cfg, j2, &mut prefix).unwrap();
        c_mtp.close_all().unwrap();
        let rep2 = r2.lock().unwrap().take().unwrap();
        assert_eq!(
            rep2.reused_tokens,
            prompt1.len() as u64,
            "turn 2 must resume strictly at Turn 1 READ prompt end (never behind written reply tokens)"
        );
        assert!(rep2.drafted > 0 && rep2.draft_accepted > 0, "turn 2 must keep MTP active after prefix reuse");

        // Compare turn 2 against a completely fresh K=0 run of prompt2.
        let mut c_k0 = make_cluster();
        let mut k0_cfg = SchedulerConfig::for_cluster(1, 4096, 16, 1);
        k0_cfg.vocab_size = 32;
        k0_cfg.enable_prefix_reuse = false;
        let rk0 = Arc::new(Mutex::new(None::<GenReport>));
        let rk0c = Arc::clone(&rk0);
        let jk0 = LaneJob {
            id: 3,
            prompt: prompt2,
            params: GenParams { max_new: 8, stop_on_eos: false, ..GenParams::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    *rk0c.lock().unwrap() = Some(d.report.unwrap());
                }
            }),
        };
        serve_pipelined_k0(&mut c_k0, k0_cfg, vec![jk0]).unwrap();
        c_k0.close_all().unwrap();
        let rep_k0 = rk0.lock().unwrap().take().unwrap();
        assert_eq!(
            rep2.generated_tokens, rep_k0.generated_tokens,
            "MTP-3 + rollback + prefix reuse must match fresh K=0 token-for-token"
        );
    }

    #[derive(Clone)]
    struct StepClock {
        origin: Instant,
        elapsed_ms: Arc<std::sync::atomic::AtomicU64>,
    }

    impl StepClock {
        fn new() -> Self {
            Self { origin: Instant::now(), elapsed_ms: Arc::default() }
        }

        fn advance(&self, ms: u64) {
            self.elapsed_ms.fetch_add(ms, Ordering::Relaxed);
        }

        fn now(&self) -> Instant {
            self.origin + Duration::from_millis(self.elapsed_ms.load(Ordering::Relaxed))
        }
    }

    thread_local! {
        static STEP_CLOCK: std::cell::RefCell<Option<StepClock>> = const { std::cell::RefCell::new(None) };
    }

    pub(super) fn step_clock() -> Instant {
        STEP_CLOCK.with_borrow(|clock| clock.as_ref().map_or_else(Instant::now, StepClock::now))
    }

    struct ScopedStepClock(Option<StepClock>);

    impl ScopedStepClock {
        fn install(clock: StepClock) -> Self {
            Self(STEP_CLOCK.replace(Some(clock)))
        }
    }

    impl Drop for ScopedStepClock {
        fn drop(&mut self) {
            STEP_CLOCK.replace(self.0.take());
        }
    }

    #[test]
    fn shared_lane_pace_pauses_losing_drafts_and_matches_k0_tokens() {
        /// Deterministic stage where `mtp_draft` costs much more than K=0 (`draft_delay >> step_delay`),
        /// proving the shared `LanePace` stops drafting after the trial window while keeping tokens
        /// identical to K=0.
        struct TimedMtpStage {
            clock: StepClock,
            step_ms: u64,
            draft_ms: u64,
            match_all: bool,
            lane_tokens: Vec<Vec<i32>>,
        }
        impl TimedMtpStage {
            fn pred(&self, hist: &[i32]) -> i32 {
                let s: i64 = hist.iter().enumerate().map(|(i, &t)| (i as i64 + 5) * (t as i64 + 11)).sum();
                ((s.abs() as usize) % 29 + 3) as i32
            }
        }
        impl CardStageBackend for TimedMtpStage {
            fn hbm_used_bytes(&self) -> u64 { 1 << 30 }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * 256)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * 256)
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
            ) -> Result<Vec<i32>, String> {
                self.clock.advance(self.step_ms);
                let mut out = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    for r in 0..s.row_count as usize {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_tokens[s.lane].truncate(pos);
                        self.lane_tokens[s.lane].push(input_tokens[cur + r]);
                        out.push(self.pred(&self.lane_tokens[s.lane]));
                    }
                    cur += s.row_count as usize;
                }
                Ok(out)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                for r in 0..tile.active_rows as usize {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_tokens[tile.lane].truncate(pos);
                    self.lane_tokens[tile.lane].push(input_tokens[r]);
                }
                Ok(Some(self.pred(&self.lane_tokens[tile.lane])))
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                _prime: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    return Ok(Vec::new());
                }
                self.clock.advance(self.draft_ms);
                let mut sim = self.lane_tokens[lane][..anchor_pos as usize].to_vec();
                sim.push(anchor_token);
                let mut drafts = Vec::with_capacity(depth);
                for _ in 0..depth {
                    let t = self.pred(&sim);
                    let d = if self.match_all { t } else { ((t + 1) % 29) + 3 };
                    drafts.push(d);
                    sim.push(d);
                }
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_tokens[lane].clear();
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(accepted_pos as usize);
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> { Ok(()) }
        }

        let run_case = |step_ms: u64, draft_ms: u64, match_all: bool, mtp: bool| -> GenReport {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("53:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci,
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: mtp,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 8,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let clock = StepClock::new();
            let _clock = ScopedStepClock::install(clock.clone());
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = TimedMtpStage {
                    clock,
                    step_ms,
                    draft_ms,
                    match_all,
                    lane_tokens: vec![Vec::new()],
                };
                serve_card_worker(&mut child_sock, &open, "pace", backend, SingleCardTransport::new())
            });
            let mut cluster = CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap();
            let mut cfg = SchedulerConfig::for_cluster(1, 4096, 16, 1);
            if mtp {
                cfg = cfg.with_builtin_mtp(3, 0);
            }
            cfg.vocab_size = 32;
            let out = Arc::new(Mutex::new(None::<GenReport>));
            let oc = Arc::clone(&out);
            let job = LaneJob {
                id: 1,
                prompt: vec![4, 5, 6, 7],
                params: GenParams { max_new: 40, stop_on_eos: false, ..GenParams::default() },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *oc.lock().unwrap() = Some(d.report.unwrap());
                    }
                }),
            };
            let mut prefix = PrefixTracker::new(1, 16);
            let mut pace = LanePace::new(1);
            serve_single_with_prefix_and_pace(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix, &mut pace).unwrap();
            cluster.close_all().unwrap();
            let rep = out.lock().unwrap().take().unwrap();
            rep
        };

        let k0 = run_case(1, 0, false, false);
        // Slow losing drafts (15 ms draft vs 1 ms step, 0 accepts): LanePace pauses drafting after trial!
        let slow = run_case(1, 15, false, true);
        assert_eq!(slow.generated_tokens, k0.generated_tokens, "paced slow MTP must match K=0 tokens");
        assert!(slow.drafted > 0, "trial window must probe MTP first");
        assert!(
            slow.drafted <= (LanePace::TRIAL as u64 + 4) * 3,
            "shared LanePace must stop losing drafts after trial, got drafted={}",
            slow.drafted
        );

        // Fast winning drafts (4 ms step + 1 ms draft, 100% 3/3 accepts => 1.25 ms/tok vs 4 ms/tok): stays on!
        let fast = run_case(4, 1, true, true);
        assert_eq!(fast.generated_tokens, k0.generated_tokens, "paced fast MTP must match K=0 tokens");
        assert!(fast.draft_accepted >= 20, "winning MTP must keep drafting, got accepted={}", fast.draft_accepted);
    }

    #[test]
    fn prompt_end_checkpoint_reuses_prefix_across_stripped_think_turns_with_mtp() {
        /// Mock stage modeling `DirectStageBackend`'s host-RAM prompt-end checkpoint and exact
        /// MTP priming invariants (`pending_mtp_h_base`, `pending_mtp_h_rows`, `pos`).
        struct CkptMtpStage {
            vocab: usize,
            lane_tokens: Vec<Vec<i32>>,
            checkpoints: Vec<BTreeMap<u64, Vec<i32>>>,
            pending_base: Vec<u64>,
            pending_rows: Vec<usize>,
            saves: Arc<Mutex<Vec<(usize, u64)>>>,
            restores: Arc<Mutex<Vec<(usize, u64)>>>,
        }
        impl CkptMtpStage {
            fn next_tok(&self, history: &[i32]) -> i32 {
                let sum: i64 = history
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| ((i as i64) + 5) * (t as i64 + 11))
                    .sum();
                ((sum.abs() as usize) % (self.vocab - 2) + 2) as i32
            }
        }
        impl CardStageBackend for CkptMtpStage {
            fn hbm_used_bytes(&self) -> u64 {
                1 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * 256)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * 256)
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
            ) -> Result<Vec<i32>, String> {
                let mut out = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    let rows = s.row_count as usize;
                    let base = self.pending_base[s.lane];
                    if s.start_pos >= base {
                        self.pending_rows[s.lane] = (s.start_pos - base) as usize;
                    } else {
                        self.pending_base[s.lane] = s.start_pos;
                        self.pending_rows[s.lane] = 0;
                    }
                    for r in 0..rows {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_tokens[s.lane].truncate(pos);
                        self.lane_tokens[s.lane].push(input_tokens[cur + r]);
                        out.push(self.next_tok(&self.lane_tokens[s.lane]));
                    }
                    self.pending_rows[s.lane] += rows;
                    cur += rows;
                }
                Ok(out)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                let rows = tile.active_rows as usize;
                let base = self.pending_base[tile.lane];
                if tile.start_pos >= base {
                    self.pending_rows[tile.lane] = (tile.start_pos - base) as usize;
                } else {
                    self.pending_base[tile.lane] = tile.start_pos;
                    self.pending_rows[tile.lane] = 0;
                }
                for r in 0..rows {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_tokens[tile.lane].truncate(pos);
                    self.lane_tokens[tile.lane].push(input_tokens[r]);
                }
                self.pending_rows[tile.lane] += rows;
                Ok(Some(self.next_tok(&self.lane_tokens[tile.lane])))
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                prime_tokens: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    return Ok(Vec::new());
                }
                let base = self.pending_base[lane];
                let anchor_h_pos = anchor_pos - 1;
                if anchor_h_pos < base {
                    return Err(format!("anchor_h_pos {anchor_h_pos} < base {base}"));
                }
                let anchor_idx = (anchor_h_pos - base) as usize;
                if anchor_idx >= self.pending_rows[lane] {
                    return Err(format!(
                        "missing h for pos {anchor_h_pos}: base={base} avail={}",
                        self.pending_rows[lane]
                    ));
                }
                if prime_tokens.len() > anchor_idx {
                    return Err(format!(
                        "prime_tokens len {} > anchor_idx {anchor_idx}",
                        prime_tokens.len()
                    ));
                }
                let mut sim = self.lane_tokens[lane][..anchor_pos as usize].to_vec();
                sim.push(anchor_token);
                let mut drafts = Vec::with_capacity(depth);
                for _ in 0..depth {
                    let t = self.next_tok(&sim);
                    drafts.push(t);
                    sim.push(t);
                }
                let drop_rows = (anchor_pos - base) as usize;
                self.pending_rows[lane] = self.pending_rows[lane].saturating_sub(drop_rows);
                self.pending_base[lane] = anchor_pos;
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_tokens[lane].clear();
                self.checkpoints[lane].clear();
                self.pending_base[lane] = 0;
                self.pending_rows[lane] = 0;
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(accepted_pos as usize);
                if accepted_pos >= self.pending_base[lane] {
                    self.pending_rows[lane] = (accepted_pos - self.pending_base[lane]) as usize;
                } else {
                    self.pending_base[lane] = accepted_pos;
                    self.pending_rows[lane] = 0;
                }
                Ok(())
            }
            fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                if self.lane_tokens[lane].len() as u64 != pos {
                    return Err(format!(
                        "save_lane_checkpoint pos mismatch: live {} != requested {pos}",
                        self.lane_tokens[lane].len()
                    ));
                }
                self.checkpoints[lane].insert(pos, self.lane_tokens[lane].clone());
                prune_checkpoint_keys(&mut self.checkpoints[lane], MAX_LANE_READ_CHECKPOINTS);
                self.saves.lock().unwrap().push((lane, pos));
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let saved_toks = self.checkpoints[lane]
                    .get(&pos)
                    .cloned()
                    .ok_or_else(|| format!("missing saved checkpoint at pos {pos}"))?;
                self.checkpoints[lane].retain(|&k, _| k <= pos);
                self.lane_tokens[lane] = saved_toks;
                // Match `DirectStageBackend::restore_lane_checkpoint` verbatim!
                self.pending_base[lane] = pos;
                self.pending_rows[lane] = 0;
                self.restores.lock().unwrap().push((lane, pos));
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let saves = Arc::new(Mutex::new(Vec::new()));
        let restores = Arc::new(Mutex::new(Vec::new()));
        let make_cluster = |sv: Arc<Mutex<Vec<(usize, u64)>>>, rs: Arc<Mutex<Vec<(usize, u64)>>>| {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("54:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci,
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: true,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 8,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = CkptMtpStage {
                    vocab: 32,
                    lane_tokens: vec![Vec::new()],
                    checkpoints: vec![BTreeMap::new()],
                    pending_base: vec![0],
                    pending_rows: vec![0],
                    saves: sv,
                    restores: rs,
                };
                serve_card_worker(&mut child_sock, &open, "ckpt-mtp", backend, SingleCardTransport::new())
            });
            CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap()
        };

        let mut cfg = SchedulerConfig::for_cluster(1, 4096, 16, 1).with_builtin_mtp(3, 4);
        cfg.vocab_size = 32;
        let run_turn = |cluster: &mut CardCluster,
                        prefix: &mut PrefixTracker,
                        prompt: Vec<i32>,
                        cache_prompt: bool|
         -> GenReport {
            let out = Arc::new(Mutex::new(None::<GenReport>));
            let oc = Arc::clone(&out);
            let job = LaneJob {
                id: 1,
                prompt,
                params: GenParams {
                    max_new: 12,
                    stop_on_eos: false,
                    cache_prompt,
                    ..GenParams::default()
                },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *oc.lock().unwrap() = Some(d.report.unwrap());
                    }
                }),
            };
            serve_single_with_prefix(cluster, &mut NullDrafter, cfg, job, prefix).unwrap();
            let rep = out.lock().unwrap().take().unwrap();
            rep
        };

        let mut cluster = make_cluster(Arc::clone(&saves), Arc::clone(&restores));
        let mut prefix = PrefixTracker::new(1, 16);

        // Turn 1: prompt length 10. Reply starts with simulated `[THINK]` tokens that Turn 2 strips.
        let p1 = vec![3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let r1 = run_turn(&mut cluster, &mut prefix, p1.clone(), true);
        assert_eq!(r1.reused_tokens, 0);
        assert_eq!(*saves.lock().unwrap(), vec![(0, 10)]);

        // Turn 2: strips Turn 1's `[THINK]` reply -> diverges at pos 10 (`held_end` misses),
        // MUST hit prompt-end checkpoint at pos 10, restore it, and match fresh prefill!
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[29, 28, 27, 26, 25]); // stripped assistant answer + Turn 2 question
        let r2 = run_turn(&mut cluster, &mut prefix, p2.clone(), true);
        assert_eq!(r2.reused_tokens, 10, "Turn 2 must reuse Turn 1 prompt-end checkpoint");
        assert_eq!(*restores.lock().unwrap(), vec![(0, 10)]);
        assert_eq!(*saves.lock().unwrap(), vec![(0, 10), (0, 15)]);

        // Turn 3: strips Turn 2's `[THINK]` reply -> MUST hit Turn 2's updated checkpoint at pos 15!
        let mut p3 = p2.clone();
        p3.extend_from_slice(&[21, 22, 23]);
        let r3 = run_turn(&mut cluster, &mut prefix, p3.clone(), true);
        assert_eq!(r3.reused_tokens, 15, "Turn 3 must reuse Turn 2 prompt-end checkpoint");
        assert_eq!(*restores.lock().unwrap(), vec![(0, 10), (0, 15)]);
        cluster.close_all().unwrap();

        // Compare Turn 2 & Turn 3 against fresh uncached prefills: must match token-for-token!
        let mut fresh_c = make_cluster(Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
        let mut fresh_p = PrefixTracker::new(1, 16);
        let r2_fresh = run_turn(&mut fresh_c, &mut fresh_p, p2, false);
        let r3_fresh = run_turn(&mut fresh_c, &mut fresh_p, p3, false);
        fresh_c.close_all().unwrap();
        assert_eq!(r2.generated_tokens, r2_fresh.generated_tokens);
        assert_eq!(r3.generated_tokens, r3_fresh.generated_tokens);
    }

    #[test]
    fn prefix_reuse_only_resumes_read_prompt_checkpoints_under_split_reading_writing_arithmetic() {
        /// Mock stage whose READING arithmetic (`exec_tile`) and WRITING arithmetic (`exec_step`)
        /// evolve recurrent state with DIFFERENT salts (`READ_SALT != WRITE_SALT`). Any resume
        /// inside or behind generated tokens would carry `WRITE_SALT` state and diverge from fresh
        /// prefill; `save_lane_checkpoint` also fails closed if any write occurred since reset/restore.
        struct SplitArithmeticStage {
            vocab: usize,
            /// Per-lane sequence of `(token_id, was_written)` entries modeling split state.
            lane_history: Vec<Vec<(i32, bool)>>,
            lane_had_write: Vec<bool>,
            /// Cap-2 READ checkpoints per lane (earliest first-prompt + latest prompt).
            checkpoints: Vec<std::collections::BTreeMap<u64, Vec<(i32, bool)>>>,
            restores: Arc<Mutex<Vec<(usize, u64)>>>,
        }
        impl SplitArithmeticStage {
            fn next_tok(&self, hist: &[(i32, bool)]) -> i32 {
                const READ_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
                const WRITE_SALT: u64 = 0xBF58_476D_1CE4_E5B9;
                let mut h = 0x1234_5678_9ABC_DEF0u64;
                for (i, &(tok, written)) in hist.iter().enumerate() {
                    let salt = if written { WRITE_SALT } else { READ_SALT };
                    h = h
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(((tok as u64) ^ salt).wrapping_add(i as u64 + 1));
                }
                ((h % (self.vocab as u64 - 2)) + 2) as i32
            }
        }
        impl CardStageBackend for SplitArithmeticStage {
            fn hbm_used_bytes(&self) -> u64 {
                1 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * 256)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * 256)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                for r in 0..tile.active_rows as usize {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_history[tile.lane].truncate(pos);
                    self.lane_history[tile.lane].push((input_tokens[r], false));
                }
                Ok(Some(self.next_tok(&self.lane_history[tile.lane])))
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
            ) -> Result<Vec<i32>, String> {
                let mut out = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    self.lane_had_write[s.lane] = true;
                    for r in 0..s.row_count as usize {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_history[s.lane].truncate(pos);
                        self.lane_history[s.lane].push((input_tokens[cur + r], true));
                        out.push(self.next_tok(&self.lane_history[s.lane]));
                    }
                    cur += s.row_count as usize;
                }
                Ok(out)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_history[lane].clear();
                self.lane_had_write[lane] = false;
                self.checkpoints[lane].clear();
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_history[lane].truncate(accepted_pos as usize);
                Ok(())
            }
            fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                if self.lane_had_write[lane] {
                    return Err("checkpoint saved after WRITING step — forbidden!".into());
                }
                if self.lane_history[lane].len() as u64 != pos {
                    return Err(format!("pos mismatch {} != {pos}", self.lane_history[lane].len()));
                }
                if self.lane_history[lane].iter().any(|&(_, written)| written) {
                    return Err("checkpoint state contains WRITTEN token!".into());
                }
                let map = &mut self.checkpoints[lane];
                map.insert(pos, self.lane_history[lane].clone());
                // Retain cap 2: earliest (first prompt) + latest (last prompt).
                while map.len() > 2 {
                    let first_k = *map.keys().next().unwrap();
                    let last_k = *map.keys().next_back().unwrap();
                    let drop_k = *map.keys().find(|&&k| k != first_k && k != last_k).unwrap();
                    map.remove(&drop_k);
                }
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let saved = self.checkpoints[lane]
                    .get(&pos)
                    .cloned()
                    .ok_or_else(|| format!("missing READ checkpoint at pos {pos}"))?;
                self.checkpoints[lane].retain(|&k, _| k <= pos);
                self.lane_history[lane] = saved;
                self.lane_had_write[lane] = false;
                self.restores.lock().unwrap().push((lane, pos));
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let make_cluster = |rs: Arc<Mutex<Vec<(usize, u64)>>>| {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("55:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci,
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: false,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 4,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = SplitArithmeticStage {
                    vocab: 32,
                    lane_history: vec![Vec::new()],
                    lane_had_write: vec![false],
                    checkpoints: vec![std::collections::BTreeMap::new()],
                    restores: rs,
                };
                serve_card_worker(&mut child_sock, &open, "split-arith", backend, SingleCardTransport::new())
            });
            CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap()
        };

        let mut cfg = SchedulerConfig::for_cluster(1, 4096, 16, 1);
        cfg.vocab_size = 32;
        let run = |c: &mut CardCluster, p: &mut PrefixTracker, prompt: Vec<i32>, cache: bool| -> GenReport {
            let out = Arc::new(Mutex::new(None::<GenReport>));
            let oc = Arc::clone(&out);
            let job = LaneJob {
                id: 1,
                prompt,
                params: GenParams {
                    max_new: 8,
                    stop_on_eos: false,
                    cache_prompt: cache,
                    ..GenParams::default()
                },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *oc.lock().unwrap() = Some(d.report.unwrap());
                    }
                }),
            };
            serve_single_with_prefix(c, &mut NullDrafter, cfg, job, p).unwrap();
            let rep = out.lock().unwrap().take().unwrap();
            rep
        };

        let restores = Arc::new(Mutex::new(Vec::new()));
        let mut c = make_cluster(Arc::clone(&restores));
        let mut prefix = PrefixTracker::new(1, 16).with_max_checkpoints(2);

        // Turn 1: READ 10 prompt tokens, WRITE 8 reply tokens.
        let p1 = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let r1 = run(&mut c, &mut prefix, p1.clone(), true);
        assert_eq!(r1.reused_tokens, 0);
        assert_eq!(prefix.stats().held_rows, 10, "only READ prompt tokens may be held");

        // Turn 2a: EXACT continuation including ALL 8 written tokens of r1 + new user tokens!
        // MUST resume at pos 10 (NOT 18!), re-reading r1 via READING arithmetic.
        let mut p2_exact = p1.clone();
        p2_exact.extend_from_slice(&r1.generated_tokens);
        p2_exact.extend_from_slice(&[20, 21, 22]);
        let r2_exact = run(&mut c, &mut prefix, p2_exact.clone(), true);
        assert_eq!(
            r2_exact.reused_tokens, 10,
            "exact continuation must resume at READ prompt end (10), never behind written tokens"
        );
        assert_eq!(*restores.lock().unwrap(), vec![(0, 10)]);
        assert_eq!(prefix.stats().held_positions, 2, "must retain both first prompt (10) and latest prompt (21)");

        // Turn 3: linear continuation after Turn 2a (exact reply included) -> resumes at pos 21 (NOT 29!).
        let mut p3 = p2_exact.clone();
        p3.extend_from_slice(&r2_exact.generated_tokens);
        p3.extend_from_slice(&[25, 26]);
        let r3 = run(&mut c, &mut prefix, p3.clone(), true);
        assert_eq!(r3.reused_tokens, p2_exact.len() as u64);
        assert_eq!(*restores.lock().unwrap(), vec![(0, 10), (0, p2_exact.len() as u64)]);

        // Turn 2b: branched follow-up from Turn 1 prompt-end (`[THINK]` stripped or alternate branch)
        // -> STILL hits first-prompt READ checkpoint at pos 10!
        let mut p2_branch = p1.clone();
        p2_branch.extend_from_slice(&[29, 28, 27, 26]);
        let r2_branch = run(&mut c, &mut prefix, p2_branch.clone(), true);
        assert_eq!(r2_branch.reused_tokens, 10, "branched turn must hit retained Turn-1 READ checkpoint");
        assert_eq!(
            *restores.lock().unwrap(),
            vec![(0, 10), (0, p2_exact.len() as u64), (0, 10)]
        );
        c.close_all().unwrap();

        // Verify ALL THREE resumed turns match completely fresh uncached prefills BIT-FOR-BIT!
        let mut cf = make_cluster(Arc::new(Mutex::new(Vec::new())));
        let mut pf = PrefixTracker::new(1, 16);
        let r2_exact_fresh = run(&mut cf, &mut pf, p2_exact, false);
        let r3_fresh = run(&mut cf, &mut pf, p3, false);
        let r2_branch_fresh = run(&mut cf, &mut pf, p2_branch, false);
        cf.close_all().unwrap();
        assert_eq!(r2_exact.generated_tokens, r2_exact_fresh.generated_tokens);
        assert_eq!(r3.generated_tokens, r3_fresh.generated_tokens);
        assert_eq!(r2_branch.generated_tokens, r2_branch_fresh.generated_tokens);
    }

    #[test]
    fn steps_run_inside_the_tiles_of_a_long_prompt_with_exact_tokens() {
        // 4 cards, tile_rows=128, Lane 0 has a 1024-token prompt (8 tiles), Lane 1 has a 6-token
        // prompt writing 24 tokens alongside it. The writer must not wait for whole tiles, and
        // both must get the tokens they get alone.
        let long_prompt: Vec<i32> = (1..=1024).collect();
        let short_prompt: Vec<i32> = vec![10, 20, 30, 40, 50, 60];
        let cfg = SchedulerConfig::for_cluster(2, 4096, 128, 4);

        // Solo reference for both jobs.
        let mut c_solo = make_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 2, Duration::ZERO);
        let solo_long = Arc::new(Mutex::new(Vec::new()));
        let solo_short = Arc::new(Mutex::new(Vec::new()));
        let err_l = Arc::new(Mutex::new(None));
        let err_s = Arc::new(Mutex::new(None));
        let st_solo = serve_pipelined_k0(
            &mut c_solo,
            cfg,
            vec![make_job(0, long_prompt.clone(), 1, Arc::new(AtomicBool::new(false)), None, Arc::clone(&solo_long), Arc::clone(&err_l))],
        )
        .unwrap();
        assert_eq!(st_solo.peak_pipeline_depth, 4, "solo reader must fill all 4 cards");
        serve_pipelined_k0(
            &mut c_solo,
            cfg,
            vec![make_job(1, short_prompt.clone(), 24, Arc::new(AtomicBool::new(false)), None, Arc::clone(&solo_short), Arc::clone(&err_s))],
        )
        .unwrap();
        c_solo.close_all().unwrap();

        // Mixed concurrent run: long reader + active writer in the same cluster.
        let (mut c_mix, inside) =
            make_counting_cluster("43:00.0,44:00.0,19:00.0,1a:00.0", 2, Duration::from_millis(8));
        let mix_long = Arc::new(Mutex::new(Vec::new()));
        let mix_short = Arc::new(Mutex::new(Vec::new()));
        let err_ml = Arc::new(Mutex::new(None));
        let err_ms = Arc::new(Mutex::new(None));
        let st_mix = serve_pipelined_k0(
            &mut c_mix,
            cfg,
            vec![
                make_job(0, long_prompt, 1, Arc::new(AtomicBool::new(false)), None, Arc::clone(&mix_long), Arc::clone(&err_ml)),
                make_job(1, short_prompt, 24, Arc::new(AtomicBool::new(false)), None, Arc::clone(&mix_short), Arc::clone(&err_ms)),
            ],
        )
        .unwrap();
        c_mix.close_all().unwrap();

        assert!(err_ml.lock().unwrap().is_none());
        assert!(err_ms.lock().unwrap().is_none());
        assert_eq!(*mix_long.lock().unwrap(), *solo_long.lock().unwrap());
        assert_eq!(*mix_short.lock().unwrap(), *solo_short.lock().unwrap());
        assert!(st_mix.total_tiles >= 9);
        assert!(inside.load(Ordering::Relaxed) >= 12, "steps waited for whole tiles: {inside:?}");
    }

    #[test]
    fn greedy_with_logprobs_matches_plain_fp32_on_bf16_near_ties_for_first_and_later_tokens_k0_and_mtp3() {
        use crate::fp8::f32_to_bf16_rne;

        // Sanity-check that our near-tie FP32 pairs really collapse to identical BF16 bit patterns.
        assert_eq!(f32_to_bf16_rne(16.00), f32_to_bf16_rne(16.04));
        assert_eq!(f32_to_bf16_rne(12.00), f32_to_bf16_rne(12.02));
        assert_eq!(f32_to_bf16_rne(10.00), f32_to_bf16_rne(10.02));

        const VOCAB: usize = 128;
        const PROMPT: &[i32] = &[1, 2, 3, 4];

        /// Deterministic stage whose FP32 head rows include BF16-collapsing near-ties on step 0
        /// (`TileDone`) and later steps (`StepDone`), a control near-tie where the smaller ID wins
        /// in FP32, an exact FP32 tie, and a `-0.0` / `+0.0` tie.
        struct NearTieFp32Stage {
            lane_tokens: Vec<Vec<i32>>,
            force_lists_on_rows: bool,
            inject_nan_step: Option<usize>,
            inject_inf_step: Option<usize>,
        }

        impl NearTieFp32Stage {
            fn row_for_history(hist: &[i32]) -> (i32, Vec<f32>) {
                let step = hist.len().saturating_sub(PROMPT.len());
                let mut row = vec![-5.0f32; VOCAB];
                match step {
                    // Step 0 (TileDone, first token): near-tie where larger ID wins in FP32.
                    0 => {
                        row[5] = 16.00;
                        row[19] = 16.04;
                    }
                    // Step 1 (StepDone): near-tie where larger ID wins in FP32 (like N5's 5 cases).
                    1 => {
                        row[7] = 12.00;
                        row[23] = 12.02;
                    }
                    // Step 2 (StepDone): control near-tie where smaller ID genuinely wins in FP32
                    // (like N5's 3 controls).
                    2 => {
                        row[6] = 16.04;
                        row[21] = 16.00;
                    }
                    // Step 3 (StepDone): exact FP32 tie -> smaller ID must win.
                    3 => {
                        row[9] = 14.50;
                        row[25] = 14.50;
                    }
                    // Step 4 (StepDone): -0.0 vs +0.0 tie -> smaller ID must win (matching FP32 `>`).
                    4 => {
                        row[8] = -0.0;
                        row[20] = 0.0;
                    }
                    // Step 5 (StepDone): another near-tie after rollback where larger ID wins in FP32.
                    5 => {
                        row[4] = 10.00;
                        row[27] = 10.02;
                    }
                    // Later steps: history-dependent clear winner so divergence propagates cleanly.
                    _ => {
                        let last = *hist.last().unwrap_or(&0) as usize;
                        let win = (last * 7 + step * 3) % (VOCAB - 4) + 3;
                        row[win] = 11.0;
                        row[(win + 1) % VOCAB] = 9.0;
                    }
                }
                let mut best_i = 0usize;
                let mut best_v = row[0];
                for (i, &v) in row.iter().enumerate().skip(1) {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                (best_i as i32, row)
            }
        }

        impl CardStageBackend for NearTieFp32Stage {
            fn hbm_used_bytes(&self) -> u64 {
                1 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * 256)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * 256)
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                snap: bool,
            ) -> Result<Vec<i32>, String> {
                Ok(self.exec_step_with_logits(input_tokens, slices, snap, false)?.0)
            }
            fn exec_step_with_logits(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
                want_logits: bool,
            ) -> Result<(Vec<i32>, Vec<f32>), String> {
                let mut tokens = Vec::new();
                let mut logits = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    for r in 0..s.row_count as usize {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_tokens[s.lane].truncate(pos);
                        self.lane_tokens[s.lane].push(input_tokens[cur + r]);
                        let step = self.lane_tokens[s.lane].len().saturating_sub(PROMPT.len());
                        let (best, mut row) = Self::row_for_history(&self.lane_tokens[s.lane]);
                        if self.inject_nan_step == Some(step) {
                            row[VOCAB - 1] = f32::NAN;
                        }
                        if self.inject_inf_step == Some(step) {
                            row[VOCAB - 1] = f32::INFINITY;
                        }
                        tokens.push(best);
                        if want_logits {
                            logits.extend_from_slice(&row);
                        }
                    }
                    cur += s.row_count as usize;
                }
                Ok((tokens, logits))
            }
            fn exec_step_scored(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                snap: bool,
                scores: Scores,
            ) -> Result<StepOutput, String> {
                let (tokens, logits_f32) =
                    self.exec_step_with_logits(input_tokens, slices, snap, scores != Scores::None)?;
                if self.force_lists_on_rows && scores == Scores::Rows {
                    let bf16 = checked_f32_to_bf16(&logits_f32)?;
                    let lists = bf16.chunks(VOCAB).flat_map(direct_row_list::list_of).collect();
                    return Ok(StepOutput { tokens, logits_f32: Vec::new(), lists });
                }
                Ok(StepOutput { tokens, logits_f32, lists: Vec::new() })
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                Ok(self.exec_tile_with_logits(input_tokens, tile, false)?.0)
            }
            fn exec_tile_with_logits(
                &mut self,
                input_tokens: &[i32],
                tile: TileArgs,
                want_logits: bool,
            ) -> Result<(Option<i32>, Vec<f32>), String> {
                for r in 0..tile.active_rows as usize {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_tokens[tile.lane].truncate(pos);
                    self.lane_tokens[tile.lane].push(input_tokens[r]);
                }
                let (best, mut row) = Self::row_for_history(&self.lane_tokens[tile.lane]);
                if self.inject_nan_step == Some(0) {
                    row[VOCAB - 1] = f32::NAN;
                }
                if self.inject_inf_step == Some(0) {
                    row[VOCAB - 1] = f32::NEG_INFINITY;
                }
                Ok((Some(best), if want_logits { row } else { Vec::new() }))
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                _prime: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    return Ok(Vec::new());
                }
                let mut sim = self.lane_tokens[lane][..anchor_pos as usize].to_vec();
                sim.push(anchor_token);
                let mut drafts = Vec::with_capacity(depth);
                for d in 0..depth {
                    let (true_next, _) = Self::row_for_history(&sim);
                    // Accept first two drafts, intentionally miss the third to force partial rollback.
                    let pred = if d < 2 { true_next } else { (true_next + 1) % (VOCAB as i32) };
                    drafts.push(pred);
                    sim.push(pred);
                }
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_tokens[lane].clear();
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(accepted_pos as usize);
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let run = |mtp: bool, logprobs: bool| -> (Vec<i32>, Vec<crate::logprobs::TokenLogprob>, GenReport) {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("54:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci,
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: mtp,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 8,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = NearTieFp32Stage {
                    lane_tokens: vec![Vec::new()],
                    force_lists_on_rows: false,
                    inject_nan_step: None,
                    inject_inf_step: None,
                };
                serve_card_worker(&mut child_sock, &open, "near-tie", backend, SingleCardTransport::new())
            });
            let mut cluster = CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap();
            let mut cfg = if mtp {
                SchedulerConfig::for_cluster(1, 4096, 16, 1).with_builtin_mtp(3, 0)
            } else {
                SchedulerConfig::for_cluster(1, 4096, 16, 1)
            };
            cfg.vocab_size = VOCAB;
            let tap = logprobs.then(|| crate::logprobs::LogprobTap::new(4));
            let params = GenParams {
                max_new: 8,
                temperature: 0.0,
                stop_on_eos: false,
                logprobs: tap.clone(),
                ..GenParams::default()
            };
            let report = Arc::new(Mutex::new(None::<GenReport>));
            let rc = Arc::clone(&report);
            let job = LaneJob {
                id: 1,
                prompt: PROMPT.to_vec(),
                params,
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *rc.lock().unwrap() = Some(d.report.unwrap());
                    }
                }),
            };
            serve_pipelined_k0(&mut cluster, cfg, vec![job]).unwrap();
            cluster.close_all().unwrap();
            let rep = report.lock().unwrap().take().unwrap();
            let lps = tap
                .map(|t| t.queue.lock().unwrap().iter().cloned().collect())
                .unwrap_or_default();
            (rep.generated_tokens.clone(), lps, rep)
        };

        let (plain_k0, _, _) = run(false, false);
        let (plain_mtp, _, rep_mtp) = run(true, false);
        let (lp_k0, lps_k0, _) = run(false, true);
        let (lp_mtp, lps_mtp, rep_lp_mtp) = run(true, true);

        assert_eq!(plain_k0[..6], [19, 23, 6, 9, 8, 27], "FP32 card argmax expectations");
        assert_eq!(plain_mtp, plain_k0, "plain MTP-3 must match plain K=0");
        assert!(rep_mtp.drafted > 0 && rep_mtp.draft_accepted > 0);
        assert_eq!(lp_k0, plain_k0, "K=0 greedy + logprobs must match plain greedy");
        assert_eq!(lp_mtp, plain_k0, "MTP-3 greedy + logprobs must match plain greedy");
        assert_eq!(rep_lp_mtp.drafted, rep_mtp.drafted);
        assert_eq!(rep_lp_mtp.draft_accepted, rep_mtp.draft_accepted);
        assert_eq!(lps_k0, lps_mtp, "K=0 and MTP-3 must report identical logprobs");
        assert_eq!(lps_k0.len(), 8);

        // Near-tie steps (0, 1, 5): FP32 logprobs distinguish the winner from the BF16-tied runner-up.
        for &(step, win, runner) in &[(0usize, 19i32, 5i32), (1, 23, 7), (2, 6, 21), (5, 27, 4)] {
            let lp = &lps_k0[step];
            assert_eq!(lp.token, win);
            assert_eq!(lp.top[0].0, win);
            assert_eq!(lp.top[1].0, runner);
            assert!((lp.logprob - lp.top[0].1).abs() < 1e-12);
            assert!(lp.top[0].1 > lp.top[1].1, "step {step}: FP32 gap must separate near-tie");
        }
        // True FP32 ties (steps 3 and 4): smaller ID comes first with identical logprob.
        for &(step, lo, hi) in &[(3usize, 9i32, 25i32), (4, 8, 20)] {
            let lp = &lps_k0[step];
            assert_eq!(lp.token, lo);
            assert_eq!(lp.top[0].0, lo);
            assert_eq!(lp.top[1].0, hi);
            assert!((lp.top[0].1 - lp.top[1].1).abs() < 1e-12);
        }

        // Helper for running `NearTieFp32Stage` with custom stage options and GenParams.
        let run_custom = |mtp: bool,
                          force_lists_on_rows: bool,
                          inject_nan_step: Option<usize>,
                          inject_inf_step: Option<usize>,
                          params: GenParams|
         -> Result<GenReport, String> {
            let pci = crate::engine::nemochonk::cards::pci::PciAddr::parse("54:00.0").unwrap();
            let (rings, _) = build_chain_rings(1, 2, 1024).unwrap();
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank: 0,
                world_size: 1,
                pci,
                accel_index: 0,
                module_id: Some(0),
                block_start: 0,
                block_end: 4,
                has_embedding: true,
                has_vision: false,
                has_final_head: true,
                has_drafter: mtp,
                max_ctx: 4096,
                lanes: 1,
                max_step_rows: 8,
                tile_rows: 16,
                border_token_bytes: 256,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::SingleCard,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: 1024,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let backend = NearTieFp32Stage {
                    lane_tokens: vec![Vec::new()],
                    force_lists_on_rows,
                    inject_nan_step,
                    inject_inf_step,
                };
                serve_card_worker(&mut child_sock, &open, "near-tie-custom", backend, SingleCardTransport::new())
            });
            let mut cluster = CardCluster::start_with(
                vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
                rings,
                Teardown::default(),
                Duration::from_secs(5),
            )
            .unwrap();
            let mut cfg = if mtp {
                SchedulerConfig::for_cluster(1, 4096, 16, 1).with_builtin_mtp(3, 0)
            } else {
                SchedulerConfig::for_cluster(1, 4096, 16, 1)
            };
            cfg.vocab_size = VOCAB;
            let report = Arc::new(Mutex::new(None::<Result<GenReport, String>>));
            let rc = Arc::clone(&report);
            let job = LaneJob {
                id: 1,
                prompt: PROMPT.to_vec(),
                params,
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *rc.lock().unwrap() = Some(d.report);
                    }
                }),
            };
            serve_pipelined_k0(&mut cluster, cfg, vec![job]).unwrap();
            cluster.close_all().unwrap();
            let res = report.lock().unwrap().take().unwrap();
            res
        };

        // Non-finite rows fail closed on first token (TileDone) and later steps (StepDone, K=0 & MTP-3).
        for &(mtp, nan_step, inf_step) in &[
            (false, Some(0), None),
            (false, None, Some(0)),
            (false, Some(1), None),
            (true, Some(1), None),
            (false, None, Some(2)),
        ] {
            let err = run_custom(
                mtp,
                false,
                nan_step,
                inf_step,
                GenParams {
                    max_new: 4,
                    temperature: 0.0,
                    stop_on_eos: false,
                    logprobs: Some(crate::logprobs::LogprobTap::new(2)),
                    ..GenParams::default()
                },
            )
            .unwrap_err();
            assert!(err.contains("nonfinite"), "expected nonfinite error, got: {err}");
        }

        // No silent fallback: Scores::Rows refuses BF16 lists instead of downgrading silently.
        let list_err = run_custom(
            false,
            true,
            None,
            None,
            GenParams {
                max_new: 4,
                temperature: 0.0,
                stop_on_eos: false,
                logprobs: Some(crate::logprobs::LogprobTap::new(2)),
                ..GenParams::default()
            },
        )
        .unwrap_err();
        assert!(
            list_err.contains("full FP32 rows were required"),
            "expected strict FP32 row refusal, got: {list_err}"
        );

        // Forced tokens on near-tie rows: forcing the FP32 winner records zero forks; forcing
        // another token records exact FP32 logits.
        let rep_force_same = run_custom(
            false,
            false,
            None,
            None,
            GenParams {
                max_new: 3,
                temperature: 0.0,
                stop_on_eos: false,
                force_tokens: Some(vec![19, 23, 6]),
                ..GenParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep_force_same.generated_tokens, vec![19, 23, 6]);
        assert!(rep_force_same.forks.is_empty());

        let rep_force_diff = run_custom(
            false,
            false,
            None,
            None,
            GenParams {
                max_new: 2,
                temperature: 0.0,
                stop_on_eos: false,
                force_tokens: Some(vec![5, 7]),
                ..GenParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep_force_diff.generated_tokens, vec![5, 7]);
        assert_eq!(rep_force_diff.forks.len(), 2);
        assert_eq!(
            (rep_force_diff.forks[0].engine_token, rep_force_diff.forks[0].forced_token),
            (19, 5)
        );
        assert_eq!(
            (rep_force_diff.forks[0].engine_logit, rep_force_diff.forks[0].forced_logit),
            (16.04, 16.00)
        );

        // Seeded sampling (temperature > 0): with vs without logprobs stays identical in K=0 and MTP-3.
        let s_k0_plain = run_custom(
            false,
            false,
            None,
            None,
            GenParams { max_new: 8, temperature: 0.9, top_p: 0.95, seed: 42, stop_on_eos: false, ..GenParams::default() },
        )
        .unwrap();
        let s_k0_lp = run_custom(
            false,
            false,
            None,
            None,
            GenParams {
                max_new: 8,
                temperature: 0.9,
                top_p: 0.95,
                seed: 42,
                stop_on_eos: false,
                logprobs: Some(crate::logprobs::LogprobTap::new(3)),
                ..GenParams::default()
            },
        )
        .unwrap();
        let s_mtp_plain = run_custom(
            true,
            false,
            None,
            None,
            GenParams { max_new: 8, temperature: 0.9, top_p: 0.95, seed: 42, stop_on_eos: false, ..GenParams::default() },
        )
        .unwrap();
        let s_mtp_lp = run_custom(
            true,
            false,
            None,
            None,
            GenParams {
                max_new: 8,
                temperature: 0.9,
                top_p: 0.95,
                seed: 42,
                stop_on_eos: false,
                logprobs: Some(crate::logprobs::LogprobTap::new(3)),
                ..GenParams::default()
            },
        )
        .unwrap();
        assert_eq!(s_k0_lp.generated_tokens, s_k0_plain.generated_tokens);
        assert_eq!(s_mtp_plain.generated_tokens, s_k0_plain.generated_tokens);
        assert_eq!(s_mtp_lp.generated_tokens, s_k0_plain.generated_tokens);
    }

    #[test]
    fn host_picked_penalties_bias_and_grammar_preserve_bf16_list_and_logprobs_parity() {
        use crate::grammar::{
            build,
            constraint::Plan,
            vocab::{Kind, TokenTable},
        };
        use crate::sampler_penalty::{Bias, Penalties, TokenMask};

        const VOCAB: usize = 1024;
        // Build a minimal valid JSON schema grammar over VOCAB tokens (ASCII bytes 0..128).
        let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        bytes.extend((128..VOCAB).map(|_| b"a".to_vec()));
        let mut kinds = vec![Kind::Text; VOCAB];
        (bytes[0], kinds[0]) = (Vec::new(), Kind::End);
        let table = Arc::new(TokenTable::new(bytes, kinds));
        let schema = crate::json::parse_json(r#"{"type":"integer"}"#).unwrap();
        let grammar = build::schema_doc(&schema).unwrap();
        let start = grammar.start().unwrap();
        let plan = Arc::new(Plan::new(grammar, table, None, start, "int".into()));

        let run_case = |lists: Option<Arc<ListCounts>>, params: GenParams| -> Vec<i32> {
            let mut c = make_scored_cluster("43:00.0,44:00.0", 1, VOCAB, None, lists);
            let mut cfg = SchedulerConfig::for_cluster(1, 4096, 16, 2);
            cfg.vocab_size = VOCAB;
            let (out, err) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None)));
            let mut job = make_job(
                1,
                vec![3, 4, 5, 6],
                params.max_new as usize,
                Arc::new(AtomicBool::new(false)),
                None,
                Arc::clone(&out),
                Arc::clone(&err),
            );
            job.params = params;
            serve_pipelined_k0(&mut c, cfg, vec![job]).unwrap();
            c.close_all().unwrap();
            assert_eq!(*err.lock().unwrap(), None);
            let toks = out.lock().unwrap().clone();
            toks
        };

        // 1. Greedy + penalties + logit_bias: BF16 list path (no raw FP32 kept) == logprobs path.
        let p_pen = GenParams {
            max_new: 12,
            temperature: 0.0,
            stop_on_eos: false,
            penalties: Penalties {
                presence: 0.8,
                frequency: 0.2,
                bias: TokenMask::new(vec![(5, Bias::Add(0.5)), (7, Bias::Ban)]),
                ..Penalties::for_vocab(VOCAB as u64)
            },
            ..GenParams::default()
        };
        let list_counts = Arc::new(ListCounts::default());
        let pen_listed = run_case(Some(Arc::clone(&list_counts)), p_pen.clone());
        let pen_lp = run_case(
            Some(Arc::new(ListCounts::default())),
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(2)), ..p_pen },
        );
        assert!(list_counts.steps.load(Ordering::Relaxed) > 0, "plain penalties must use Scores::Lists");
        assert_eq!(pen_lp, pen_listed, "adding logprobs to penalties/bias must preserve tokens");

        // 2. Greedy + grammar: BF16 list path == logprobs path.
        let p_gram = GenParams {
            max_new: 6,
            temperature: 0.0,
            stop_on_eos: false,
            grammar: Some(plan),
            penalties: Penalties::for_vocab(VOCAB as u64),
            ..GenParams::default()
        };
        let gram_counts = Arc::new(ListCounts::default());
        let gram_listed = run_case(Some(Arc::clone(&gram_counts)), p_gram.clone());
        let gram_lp = run_case(
            Some(Arc::new(ListCounts::default())),
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(2)), ..p_gram },
        );
        assert!(gram_counts.steps.load(Ordering::Relaxed) > 0, "plain grammar must use Scores::Lists");
        assert_eq!(gram_lp, gram_listed, "adding logprobs to grammar must preserve tokens");

        // 3. Seeded sampling (temperature > 0): BF16 list path == logprobs path.
        let p_samp = GenParams {
            max_new: 12,
            temperature: 0.8,
            top_k: 20,
            seed: 42,
            stop_on_eos: false,
            ..GenParams::default()
        };
        let samp_counts = Arc::new(ListCounts::default());
        let samp_listed = run_case(Some(Arc::clone(&samp_counts)), p_samp.clone());
        let samp_lp = run_case(
            Some(Arc::new(ListCounts::default())),
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(2)), ..p_samp },
        );
        assert!(samp_counts.steps.load(Ordering::Relaxed) > 0, "plain sampled must use Scores::Lists");
        assert_eq!(samp_lp, samp_listed, "adding logprobs to seeded sampling must preserve tokens");
    }

    #[test]
    fn verify_steps_keep_each_rows_single_token_score_precision() {
        use crate::engine::nemochonk::cards::decode_cache::step_ctx_bucket;
        use crate::engine::nemochonk::sparse::DsaGeometry;
        use crate::engine::nemochonk::spec::tests::nano_spec_for_tests;

        let spec = nano_spec_for_tests();
        let capacity = 262_144;
        let opts = spec.default_state_opts(capacity, 1);
        let geom = DsaGeometry::from_spec(&spec, &spec.dsa, opts.kv_format, opts.indexer_format).unwrap();
        assert!(geom.is_fp8_indexer());
        for edge in [32_768u64, 65_536, 131_072] {
            for start in edge - 4..=edge + 4 {
                let rows = 1 + verify_draft_room(start, capacity).min(3);
                let expected = if edge == 65_536 && start < edge { edge - start } else { 4 };
                assert_eq!(rows, expected);
                for fine in [false, true] {
                    let bucket = |end| step_ctx_bucket(end, capacity as u32, fine).unwrap();
                    let verify = bucket(start + rows);
                    for pos in start..start + rows {
                        let single = bucket(pos + 1);
                        assert!(single <= verify);
                        assert_eq!(geom.decode_raw_bf16(verify), geom.decode_raw_bf16(single));
                    }
                }
            }
            assert_eq!(verify_draft_room(edge - 2, edge), 1);
            assert_eq!(verify_draft_room(edge - 1, edge), 0);
            assert_eq!(verify_draft_room(edge, edge), 0);
        }
    }

    /// A built-in MTP step used to cross the edge: its first rows were scored in BF16 and K=0 scored them in FP32.
    #[test]
    fn no_drafter_crosses_the_score_format_edge() {
        let capacity = 262_144;
        for (anchor, want) in [(65_531, 4), (65_532, 3), (65_533, 2), (65_534, 1), (65_535, 0), (65_536, 4)] {
            assert_eq!(draft_width_limit(256, anchor, capacity, Some(4)), want, "anchor {anchor}");
            assert_eq!(draft_width_limit(256, anchor, capacity, None).min(4), want, "anchor {anchor}, unpinned");
        }
        assert_eq!(draft_width_limit(3, 100, capacity, None), 2, "the reply's own end");
        assert_eq!(draft_width_limit(0, 100, capacity, None), 0);
        assert_eq!(draft_width_limit(256, capacity - 2, capacity, None), 1, "the context's end");
        assert_eq!(draft_width_limit(256, 100, capacity, Some(0)), 0);
    }

    #[test]
    fn plan_next_prompt_tile_and_prune_checkpoint_keys_invariants() {
        // 1. Prune preserves earliest head + latest tail deterministically across all caps.
        let mut m: BTreeMap<usize, usize> = (1..=8).map(|k| (k, k)).collect();
        prune_checkpoint_keys(&mut m, 4);
        assert_eq!(m.keys().copied().collect::<Vec<_>>(), vec![1, 2, 7, 8]);
        prune_checkpoint_keys(&mut m, 2);
        assert_eq!(m.keys().copied().collect::<Vec<_>>(), vec![1, 8]);
        prune_checkpoint_keys(&mut m, 1);
        assert_eq!(m.keys().copied().collect::<Vec<_>>(), vec![8]);

        // 2. Full T=1,024 tiles are never split; short tails <= 32 reuse the preceding full-tile
        //    boundary with zero extra tile launches; larger partial tails (> 32) split cleanly
        //    without creating one-off >=32 multiple-of-16 prefill widths.
        for &(prompt_len, expected_pre_pos, expected_last_rows, expected_tiles) in &[
            (8_201usize, Some(8_192usize), 9usize, 9usize),      // Flash 8K: 0 extra tiles!
            (8_224usize, Some(8_192usize), 32usize, 9usize),     // 8*1024 + 32: 0 extra tiles!
            (8_225usize, Some(8_223usize), 2usize, 10usize),     // tail=33 -> 31+2 (avoids 32%16==0!)
            (8_185usize, Some(8_184usize), 1usize, 9usize),      // 7*1024 + 1017 -> 1016+1
            (8_193usize, Some(8_192usize), 1usize, 9usize),      // 8*1024 + 1: 0 extra tiles!
            (8_192usize, Some(7_168usize), 1_024usize, 8usize),  // exact multiple of 1,024 (never split)
            (131_058usize, Some(131_057usize), 1usize, 129usize), // Flash 128K benchmark length
            (262_133usize, Some(262_132usize), 1usize, 257usize), // Flash 256K benchmark length
            (1_046_495usize, Some(1_046_494usize), 1usize, 1023usize), // Flash 1M benchmark length
            (1_046_497usize, Some(1_046_495usize), 2usize, 1023usize), // tail=993 -> 991+2 (avoids 992%16==0!)
            (500usize, Some(499usize), 1usize, 2usize),          // single-tile prompt > 32
            (32usize, None, 32usize, 1usize),                    // short prompt <= 32: 0 extra tiles
            (6usize, None, 6usize, 1usize),                      // tiny prompt: 0 extra tiles
            (1_024usize, None, 1_024usize, 1usize),              // single full T=1,024 tile (never split)
            (1usize, None, 1usize, 1usize),                      // 1-token prompt
        ] {
            let mut start = 0usize;
            let mut saved_pre = None;
            let mut last_take = 0usize;
            let mut tiles = 0usize;
            while start < prompt_len {
                let (take, save_after) =
                    plan_next_prompt_tile(start, prompt_len, 1_024, saved_pre.is_none());
                assert!(take >= 1 && start + take <= prompt_len);
                if save_after {
                    assert!(saved_pre.is_none(), "at most one pre-end save per prompt");
                    let pre = start + take;
                    assert!(pre > 0 && pre < prompt_len);
                    // Must never introduce a new one-off >=32 multiple-of-16 sub-tile!
                    if take < 1_024 && take >= 32 {
                        assert_ne!(take % 16, 0, "prompt={prompt_len} split into cached width {take}");
                    }
                    saved_pre = Some(pre);
                }
                last_take = take;
                start += take;
                tiles += 1;
            }
            assert_eq!(start, prompt_len);
            assert_eq!(saved_pre, expected_pre_pos, "prompt_len={prompt_len}");
            assert_eq!(last_take, expected_last_rows, "prompt_len={prompt_len}");
            assert_eq!(tiles, expected_tiles, "prompt_len={prompt_len}");
        }
        // Small tile_rows (e.g. tile_rows=16, prompt=40 -> 16+16+8, 3 tiles, pre-end at 32).
        let mut start = 0usize;
        let mut saved_pre = None;
        let mut tiles = 0usize;
        while start < 40 {
            let (take, save_after) = plan_next_prompt_tile(start, 40, 16, saved_pre.is_none());
            if save_after {
                saved_pre = Some(start + take);
            }
            start += take;
            tiles += 1;
        }
        assert_eq!((saved_pre, tiles), (Some(32), 3));
    }

    #[test]
    fn canonical_tail_decomp_invariants_across_large_tiles() {
        // P3-35: When `tile_rows > 1,024` (`2048/4096/8192`), partial tails `< tile_rows` must
        // decompose into canonical `1,024`-row chunks + at most one `< 1,024` remainder (ZERO
        // `> 1,024` non-canonical tiles!), preserving exact position conservation and pre-end
        // checkpoints across both `save_pre_end = true` and `false`.
        let prompts = [
            1usize, 32, 500, 1_024, 1_033, 2_048, 5_120, 5_152, 8_192, 8_201, 13_008, 31_744,
            65_000, 131_071, 261_120, 1_048_576,
        ];
        for &tile_rows in &[2_048usize, 4_096, 8_192] {
            for &prompt_len in &prompts {
                for save_mode in [false, true] {
                    let mut start = 0usize;
                    let mut saved_pre: Option<usize> = None;
                    let mut widths: Vec<usize> = Vec::new();
                    while start < prompt_len {
                        let (take, save_after) = plan_next_prompt_tile(
                            start,
                            prompt_len,
                            tile_rows,
                            save_mode && saved_pre.is_none(),
                        );
                        assert!(
                            take >= 1 && take <= tile_rows && start + take <= prompt_len,
                            "T={tile_rows} L={prompt_len} save={save_mode} start={start}: invalid take={take}"
                        );
                        // Core P3-35 invariant: NEVER emit a non-canonical > 1,024-row tail!
                        assert!(
                            take == tile_rows || take <= CANONICAL_TAIL_TILE_ROWS,
                            "T={tile_rows} L={prompt_len} save={save_mode}: illegal >1024 partial tile take={take}"
                        );
                        if save_after {
                            assert!(save_mode && saved_pre.is_none(), "at most one pre-end save");
                            let pre = start + take;
                            assert!(pre > 0 && pre < prompt_len);
                            if take < CANONICAL_TAIL_TILE_ROWS && take >= 32 {
                                assert_ne!(
                                    take % 16,
                                    0,
                                    "T={tile_rows} L={prompt_len}: split into cached width {take}"
                                );
                            }
                            saved_pre = Some(pre);
                        }
                        widths.push(take);
                        start += take;
                    }
                    assert_eq!(start, prompt_len);
                    assert_eq!(widths.iter().sum::<usize>(), prompt_len);
                    if save_mode
                        && prompt_len > PRE_END_TAIL_THRESHOLD
                        && prompt_len != tile_rows
                        && prompt_len != CANONICAL_TAIL_TILE_ROWS
                    {
                        assert!(
                            saved_pre.is_some(),
                            "T={tile_rows} L={prompt_len}: expected a strictly pre-end checkpoint"
                        );
                    }
                }
            }
        }
        // Exact decomposition check for live `p32-n-t8k` case `31,744` at `T=4,096` (`7*4096 + 3*1024`)
        // and `T=8,192` (`3*8192 + 7*1024`) — ZERO unaligned rows and exact pre-end checkpoint `30,720`!
        let collect = |len: usize, tile: usize| -> (Vec<usize>, Option<usize>) {
            let mut s = 0usize;
            let mut pre = None;
            let mut out = Vec::new();
            while s < len {
                let (t, sa) = plan_next_prompt_tile(s, len, tile, pre.is_none());
                if sa {
                    pre = Some(s + t);
                }
                out.push(t);
                s += t;
            }
            (out, pre)
        };
        assert_eq!(
            collect(31_744, 4_096),
            (vec![4_096, 4_096, 4_096, 4_096, 4_096, 4_096, 4_096, 1_024, 1_024, 1_024], Some(30_720))
        );
        assert_eq!(
            collect(31_744, 8_192),
            (vec![8_192, 8_192, 8_192, 1_024, 1_024, 1_024, 1_024, 1_024, 1_024, 1_024], Some(30_720))
        );
        assert_eq!(
            collect(13_008, 8_192),
            (vec![8_192, 1_024, 1_024, 1_024, 1_024, 719, 1], Some(13_007))
        );
        assert_eq!(
            collect(261_120, 4_096).1,
            Some(260_096)
        );
    }

    #[test]
    fn flash_4stage_exact_repeat_mtp3_to_k0_and_multiturn_prefix_reuse() {
        /// Single-stage and pipeline mock modeling strict READ-only checkpoints, split
        /// READING/WRITING arithmetic, exact `pos` enforcement on `save_lane_checkpoint`, and
        /// built-in MTP priming invariants on the final stage (`pending_base`, `pending_rows`).
        struct PrefixStage {
            rank: usize,
            world_size: usize,
            vocab: usize,
            row_bytes: usize,
            rx_buf: Arc<Mutex<Vec<u8>>>,
            tx_buf: Arc<Mutex<Vec<u8>>>,
            lane_hist: Vec<Vec<(i32, bool)>>,
            lane_had_write: Vec<bool>,
            checkpoints: Vec<BTreeMap<u64, Vec<(i32, bool)>>>,
            pending_base: Vec<u64>,
            pending_rows: Vec<usize>,
            restores: Arc<Mutex<Vec<(usize, usize, u64)>>>,
        }
        impl PrefixStage {
            fn next_tok(&self, hist: &[(i32, bool)]) -> i32 {
                const READ_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
                const WRITE_SALT: u64 = 0xBF58_476D_1CE4_E5B9;
                let mut h = 0x243F_6A88_85A3_08D3u64;
                for (i, &(tok, written)) in hist.iter().enumerate() {
                    let salt = if written { WRITE_SALT } else { READ_SALT };
                    h = h
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(((tok as u64) ^ salt).wrapping_add(i as u64 + 1));
                }
                ((h % (self.vocab as u64 - 2)) + 2) as i32
            }
        }
        impl CardStageBackend for PrefixStage {
            fn hbm_used_bytes(&self) -> u64 {
                72 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, rows as u64 * self.row_bytes as u64)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, rows as u64 * self.row_bytes as u64)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                let rows = tile.active_rows as usize;
                let base = self.pending_base[tile.lane];
                if tile.start_pos >= base {
                    self.pending_rows[tile.lane] = (tile.start_pos - base) as usize;
                } else {
                    self.pending_base[tile.lane] = tile.start_pos;
                    self.pending_rows[tile.lane] = 0;
                }
                for r in 0..rows {
                    let off = r * self.row_bytes;
                    let tok = if self.rank == 0 {
                        input_tokens[r]
                    } else {
                        let rx = self.rx_buf.lock().unwrap();
                        i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                    };
                    {
                        let mut tx = self.tx_buf.lock().unwrap();
                        tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                    }
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_hist[tile.lane].truncate(pos);
                    self.lane_hist[tile.lane].push((tok, false));
                }
                self.pending_rows[tile.lane] += rows;
                if self.rank + 1 == self.world_size {
                    Ok(Some(self.next_tok(&self.lane_hist[tile.lane])))
                } else {
                    Ok(None)
                }
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
            ) -> Result<Vec<i32>, String> {
                let mut out = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    self.lane_had_write[s.lane] = true;
                    let rows = s.row_count as usize;
                    let base = self.pending_base[s.lane];
                    if s.start_pos >= base {
                        self.pending_rows[s.lane] = (s.start_pos - base) as usize;
                    } else {
                        self.pending_base[s.lane] = s.start_pos;
                        self.pending_rows[s.lane] = 0;
                    }
                    for r in 0..rows {
                        let off = (cur + r) * self.row_bytes;
                        let tok = if self.rank == 0 {
                            input_tokens[cur + r]
                        } else {
                            let rx = self.rx_buf.lock().unwrap();
                            i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                        };
                        {
                            let mut tx = self.tx_buf.lock().unwrap();
                            tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                        }
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_hist[s.lane].truncate(pos);
                        self.lane_hist[s.lane].push((tok, true));
                        if self.rank + 1 == self.world_size {
                            out.push(self.next_tok(&self.lane_hist[s.lane]));
                        }
                    }
                    self.pending_rows[s.lane] += rows;
                    cur += rows;
                }
                Ok(out)
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                prime_tokens: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    return Ok(Vec::new());
                }
                let base = self.pending_base[lane];
                let anchor_h_pos = anchor_pos - 1;
                if anchor_h_pos < base {
                    return Err(format!("anchor_h_pos {anchor_h_pos} < base {base}"));
                }
                let anchor_idx = (anchor_h_pos - base) as usize;
                if anchor_idx >= self.pending_rows[lane] {
                    return Err(format!(
                        "missing h for pos {anchor_h_pos}: base={base} avail={}",
                        self.pending_rows[lane]
                    ));
                }
                if prime_tokens.len() > anchor_idx {
                    return Err(format!(
                        "prime_tokens len {} > anchor_idx {anchor_idx}",
                        prime_tokens.len()
                    ));
                }
                let mut sim = self.lane_hist[lane][..anchor_pos as usize].to_vec();
                sim.push((anchor_token, true));
                let mut drafts = Vec::with_capacity(depth);
                for _ in 0..depth {
                    let t = self.next_tok(&sim);
                    drafts.push(t);
                    sim.push((t, true));
                }
                let drop_rows = (anchor_pos - base) as usize;
                self.pending_rows[lane] = self.pending_rows[lane].saturating_sub(drop_rows);
                self.pending_base[lane] = anchor_pos;
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_hist[lane].clear();
                self.lane_had_write[lane] = false;
                self.checkpoints[lane].clear();
                self.pending_base[lane] = 0;
                self.pending_rows[lane] = 0;
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_hist[lane].truncate(accepted_pos as usize);
                if accepted_pos >= self.pending_base[lane] {
                    self.pending_rows[lane] = (accepted_pos - self.pending_base[lane]) as usize;
                } else {
                    self.pending_base[lane] = accepted_pos;
                    self.pending_rows[lane] = 0;
                }
                Ok(())
            }
            fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                if self.lane_had_write[lane] {
                    return Err(format!("stage {}: checkpoint saved after WRITING step", self.rank));
                }
                if self.lane_hist[lane].len() as u64 != pos {
                    return Err(format!(
                        "stage {} lane {lane} pos mismatch: live {} != requested {pos}",
                        self.rank,
                        self.lane_hist[lane].len()
                    ));
                }
                if self.lane_hist[lane].iter().any(|&(_, w)| w) {
                    return Err("checkpoint contains WRITTEN token".into());
                }
                self.checkpoints[lane].insert(pos, self.lane_hist[lane].clone());
                prune_checkpoint_keys(&mut self.checkpoints[lane], MAX_LANE_READ_CHECKPOINTS);
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let saved = self.checkpoints[lane]
                    .get(&pos)
                    .cloned()
                    .ok_or_else(|| {
                        let held: Vec<u64> = self.checkpoints[lane].keys().copied().collect();
                        format!("stage {} lane {lane}: missing checkpoint pos {pos} in {held:?}", self.rank)
                    })?;
                self.checkpoints[lane].retain(|&k, _| k <= pos);
                self.lane_hist[lane] = saved;
                self.lane_had_write[lane] = false;
                self.pending_base[lane] = pos;
                self.pending_rows[lane] = 0;
                self.restores.lock().unwrap().push((self.rank, lane, pos));
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let make_cluster = |n: usize, restores: Arc<Mutex<Vec<(usize, usize, u64)>>>| -> CardCluster {
            let addrs = parse_pci_list("19:00.0,1a:00.0,43:00.0,44:00.0").unwrap();
            assert!(n <= addrs.len());
            let row_bytes = 16usize;
            let max_slot = row_bytes * 1_024;
            let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
            let mut launched = Vec::with_capacity(n);
            for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
                let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
                let spec = WorkerOpenSpec {
                    rank,
                    world_size: n,
                    pci,
                    accel_index: rank as u32,
                    module_id: Some(rank as u8),
                    block_start: rank * 13,
                    block_end: (rank + 1) * 13,
                    has_embedding: rank == 0,
                    has_vision: false,
                    has_final_head: rank + 1 == n,
                    has_drafter: rank + 1 == n,
                    max_ctx: 1_048_576,
                    lanes: 1,
                    max_step_rows: 8,
                    tile_rows: 1_024,
                    border_token_bytes: row_bytes as u64,
                    planned_hbm_bytes: 72 << 30,
                    transport_kind: TransportKind::HostMemory,
                    allow_network_firmware: false,
                    ring_slots: 2,
                    max_slot_bytes: max_slot,
                    kv_format_tag: 0,
                    indexer_format_tag: 0,
                    vision_max_patches: 0,
                    model_dir: PathBuf::from("/model"),
                    kernels_dir: PathBuf::from("/kernels"),
                };
                let rs = Arc::clone(&restores);
                let handle = std::thread::spawn(move || {
                    let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                    let rx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                    let tx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                    let io = SimIo { rx_buf: Arc::clone(&rx), tx_buf: Arc::clone(&tx) };
                    let backend = PrefixStage {
                        rank,
                        world_size: n,
                        vocab: 64,
                        row_bytes,
                        rx_buf: rx,
                        tx_buf: tx,
                        lane_hist: vec![Vec::new()],
                        lane_had_write: vec![false],
                        checkpoints: vec![BTreeMap::new()],
                        pending_base: vec![0],
                        pending_rows: vec![0],
                        restores: rs,
                    };
                    let transport =
                        HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(5), io, tx_map, rx_map);
                    serve_card_worker(&mut child_sock, &open, "read-prefix", backend, transport)
                });
                launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
            }
            CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap()
        };

        let run_req = |c: &mut CardCluster,
                       p: &mut PrefixTracker,
                       prompt: Vec<i32>,
                       spec_k: Option<u64>,
                       cache_prompt: bool|
         -> (GenReport, u64) {
            let mut cfg = SchedulerConfig::for_cluster(1, 1_048_576, 1_024, c.world_size()).with_builtin_mtp(3, 0);
            cfg.vocab_size = 64;
            let out = Arc::new(Mutex::new(None::<GenReport>));
            let cached_ev = Arc::new(Mutex::new(0u64));
            let oc = Arc::clone(&out);
            let ce = Arc::clone(&cached_ev);
            let job = LaneJob {
                id: 1,
                prompt,
                params: GenParams {
                    max_new: 10,
                    stop_on_eos: false,
                    spec_k,
                    cache_prompt,
                    ..GenParams::default()
                },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| match ev {
                    LaneOut::PromptCached(n) => *ce.lock().unwrap() = n,
                    LaneOut::Done(d) => *oc.lock().unwrap() = Some(d.report.unwrap()),
                    _ => {}
                }),
            };
            serve_single_with_prefix(c, &mut NullDrafter, cfg, job, p).unwrap();
            let rep = out.lock().unwrap().take().unwrap();
            let cev = *cached_ev.lock().unwrap();
            (rep, cev)
        };

        // The producer has to opt in too. A disabled request leaves no checkpoint,
        // even when its identical successor asks for reuse.
        for stages in [1, 4] {
            let restores = Arc::new(Mutex::new(Vec::new()));
            let mut c = make_cluster(stages, Arc::clone(&restores));
            let mut p = PrefixTracker::new(1, 1_024);
            for len in [32_768usize, 65_536, 131_072] {
                let mut prompt: Vec<_> = (0..len).map(|i| (i % 60 + 2) as i32).collect();
                let (cold, event) = run_req(&mut c, &mut p, prompt.clone(), Some(3), false);
                assert_eq!((cold.reused_tokens, event, p.stats().held_positions), (0, 0, 0));
                let (first, event) = run_req(&mut c, &mut p, prompt.clone(), Some(0), true);
                assert_eq!((first.reused_tokens, event), (0, 0));
                assert_eq!(first.generated_tokens, cold.generated_tokens);
                let before_last = (len - 1_024) as u64;
                for k in [3, 0] {
                    let (repeat, event) = run_req(&mut c, &mut p, prompt.clone(), Some(k), true);
                    assert_eq!((repeat.reused_tokens, event), (before_last, before_last));
                    assert_eq!(repeat.generated_tokens, cold.generated_tokens);
                }
                prompt.push(12);
                let (extended, event) = run_req(&mut c, &mut p, prompt, Some(0), true);
                assert_eq!((extended.reused_tokens, event), (len as u64, len as u64));
                let mut actual = std::mem::take(&mut *restores.lock().unwrap());
                actual.sort_unstable();
                let expected: Vec<_> = (0..stages)
                    .flat_map(|rank| [before_last, before_last, len as u64].map(|pos| (rank, 0, pos)))
                    .collect();
                assert_eq!(actual, expected);
            }
            c.close_all().unwrap();
        }

        let restores = Arc::new(Mutex::new(Vec::new()));
        let mut cluster = make_cluster(4, Arc::clone(&restores));
        let mut prefix = PrefixTracker::new(1, 1_024);

        // 1. Exact `bench_client.py` 8K sequence: Request A (8,201 tokens, MTP-3) ->
        //    Request B (EXACT SAME 8,201 tokens, K=0) -> Request C (3rd identical repeat, MTP-3).
        //    Because 8,201 = 8*1,024 + 9 (tail <= 32), Turn 1 saves at 8,192 with 0 extra tiles
        //    and Request B/C reuse 8,192 (>= 8,201 - 32 = 8,169)!
        let p_8k: Vec<i32> = (0..8_201).map(|i| ((i * 7 + 3) % 60 + 2) as i32).collect();
        let (ra, ca) = run_req(&mut cluster, &mut prefix, p_8k.clone(), Some(3), true);
        assert_eq!((ra.reused_tokens, ca), (0, 0));

        let (rb, cb) = run_req(&mut cluster, &mut prefix, p_8k.clone(), Some(0), true);
        assert_eq!(rb.reused_tokens, 8_192, "Request B K=0 must reuse 8,192/8,201 tokens");
        assert_eq!(cb, 8_192, "PromptCached event must report 8,192");
        assert!(rb.reused_tokens >= (p_8k.len() as u64) - 32);
        assert_eq!(rb.generated_tokens, ra.generated_tokens, "K=0 cached repeat must match MTP-3 token-for-token");

        let (rc, cc) = run_req(&mut cluster, &mut prefix, p_8k.clone(), Some(3), true);
        assert_eq!((rc.reused_tokens, cc), (8_192, 8_192), "3rd identical repeat must still hit 8,192");
        assert_eq!(rc.generated_tokens, ra.generated_tokens);

        // 2. Multi-turn extension (+40 tokens > 32) from Turn 1 -> hits Turn 1 prompt-end 8,201,
        //    saves Turn 2 pre-end 8,240 + prompt-end 8,241 (4 checkpoints: [8192, 8201, 8240, 8241])!
        let mut p_turn2 = p_8k.clone();
        p_turn2.extend((0..40).map(|i| ((i * 13 + 7) % 60 + 2) as i32));
        let (rt2, ct2) = run_req(&mut cluster, &mut prefix, p_turn2.clone(), Some(3), true);
        assert_eq!((rt2.reused_tokens, ct2), (8_201, 8_201), "Turn 2 must hit Turn 1 prompt-end 8,201");

        // 3. Exact repeat of Turn 2 (K=0) -> hits Turn 2 pre-end checkpoint at len - 1 (8,240)!
        let (rt2_rep, _) = run_req(&mut cluster, &mut prefix, p_turn2.clone(), Some(0), true);
        assert_eq!(rt2_rep.reused_tokens, (p_turn2.len() - 1) as u64);
        assert_eq!(rt2_rep.generated_tokens, rt2.generated_tokens);

        // 4. Branched follow-up from Turn 1 (+4 tokens) -> STILL hits retained Turn 1 prompt-end 8,201!
        let mut p_branch = p_8k.clone();
        p_branch.extend_from_slice(&[55, 54, 53, 52]);
        let (rbr, _) = run_req(&mut cluster, &mut prefix, p_branch.clone(), Some(0), true);
        assert_eq!(rbr.reused_tokens, 8_201, "branched follow-up must hit Turn 1 prompt-end 8,201");

        // 5. Exact T=1,024 multiple (8,192) repeated -> reuses 7,168 without splitting full tile!
        let p_exact_tile: Vec<i32> = (0..8_192).map(|i| ((i * 5 + 11) % 60 + 2) as i32).collect();
        let (rm1, _) = run_req(&mut cluster, &mut prefix, p_exact_tile.clone(), Some(3), true);
        let (rm2, _) = run_req(&mut cluster, &mut prefix, p_exact_tile, Some(0), true);
        assert_eq!(rm2.reused_tokens, 7_168);
        assert_eq!(rm2.generated_tokens, rm1.generated_tokens);

        // 6. Large partial tail matching Flash 128K/1M (2,034 = 1,024 + 1,010) -> reuses 2,033!
        let p_1010: Vec<i32> = (0..2_034).map(|i| ((i * 5 + 17) % 60 + 2) as i32).collect();
        let (r1010_a, _) = run_req(&mut cluster, &mut prefix, p_1010.clone(), Some(3), true);
        let (r1010_b, _) = run_req(&mut cluster, &mut prefix, p_1010, Some(0), true);
        assert_eq!(r1010_b.reused_tokens, 2_033);
        assert_eq!(r1010_b.generated_tokens, r1010_a.generated_tokens);

        // 7. Tail=993 (2,017 = 1,024 + 993, where 992 % 16 == 0) -> tail=2 -> reuses 2,015!
        let p_993: Vec<i32> = (0..2_017).map(|i| ((i * 3 + 9) % 60 + 2) as i32).collect();
        let (r993_a, _) = run_req(&mut cluster, &mut prefix, p_993.clone(), Some(3), true);
        let (r993_b, _) = run_req(&mut cluster, &mut prefix, p_993, Some(0), true);
        assert_eq!(r993_b.reused_tokens, 2_015);
        assert_eq!(r993_b.generated_tokens, r993_a.generated_tokens);

        // 8. Short prompt (32 < 500 < 1,024) repeated -> reuses 499/500!
        let p_short: Vec<i32> = (0..500).map(|i| ((i * 11 + 2) % 60 + 2) as i32).collect();
        let (rs1, _) = run_req(&mut cluster, &mut prefix, p_short.clone(), Some(3), true);
        let (rs2, _) = run_req(&mut cluster, &mut prefix, p_short, Some(0), true);
        assert_eq!(rs2.reused_tokens, 499);
        assert_eq!(rs2.generated_tokens, rs1.generated_tokens);

        // 9. Verify every stage participated in every restore (4 stages x 9 restores = 36).
        assert_eq!(restores.lock().unwrap().len(), 4 * 9);
        cluster.close_all().unwrap();

        // 9. Verify cold uncached K=0 parity for Turn 2 and Branch!
        let mut fresh = make_cluster(4, Arc::new(Mutex::new(Vec::new())));
        let mut fp = PrefixTracker::new(1, 1_024);
        let (rt2_cold, _) = run_req(&mut fresh, &mut fp, p_turn2, Some(0), false);
        let (rbr_cold, _) = run_req(&mut fresh, &mut fp, p_branch, Some(0), false);
        fresh.close_all().unwrap();
        assert_eq!(rt2.generated_tokens, rt2_cold.generated_tokens);
        assert_eq!(rbr.generated_tokens, rbr_cold.generated_tokens);
    }

    #[test]
    fn extended_checkpoint_preserves_the_last_wide_tile() {
        // Half of a wide tile is read in tiles of 1,024 rows, with the checkpoint between the last two.
        assert_eq!(plan_next_prompt_tile(0, 6_144, 4_096, true), (4_096, false));
        assert_eq!(plan_next_prompt_tile(4_096, 6_144, 4_096, true), (1_024, true));
        assert_eq!(plan_next_prompt_tile(5_120, 6_144, 4_096, false), (1_024, false));
        for (tile, tail) in [(2048, 1024), (4096, 1024), (8192, 512), (2048, 64)] {
            let start = 15 * tile;
            let len = start + tail;
            for save in [false, true] {
                assert_eq!(plan_next_prompt_tile(start - tile, len, tile, save), (tile, save));
                assert_eq!(plan_next_prompt_tile(start, len, tile, save), (tail, false));
            }
            // (a whole tile of 1,024 rows is one program, as in a load of that width)
            if tail == CANONICAL_TAIL_TILE_ROWS {
                assert_eq!(plan_next_prompt_tile(0, tail, tile, true), (tail, false));
                continue;
            }
            assert_eq!(plan_next_prompt_tile(0, tail, tile, true), (tail / 2, true));
            assert_eq!(plan_next_prompt_tile(tail / 2, tail, tile, true), (tail / 2, false));
        }
    }

    #[test]
    fn prefill_buckets_env_parser_and_decomposition_invariants() {
        // 1. Pre-open env parser accepts only unset, 0/false, and 1/true; refuses all invalid values.
        assert_eq!(parse_prefill_buckets_env(None), Ok(false));
        for v in ["0", " 0 ", "false", "FALSE", "False"] {
            assert_eq!(parse_prefill_buckets_env(Some(v)), Ok(false), "raw={v:?}");
        }
        for v in ["1", " 1 ", "true", "TRUE", "True"] {
            assert_eq!(parse_prefill_buckets_env(Some(v)), Ok(true), "raw={v:?}");
        }
        for bad in ["", "   ", "2", "-1", "yes", "no", "on", "off", "bucket"] {
            let err = parse_prefill_buckets_env(Some(bad)).unwrap_err();
            assert!(
                err.contains(PREFILL_BUCKETS_ENV),
                "error {err:?} should name {PREFILL_BUCKETS_ENV}"
            );
        }

        // 2. Canonical decomposition across all required arbitrary lengths (1..1M) + exhaustive 1..=2,060.
        let required_lengths = [
            1usize, 7, 63, 64, 65, 511, 512, 1_009, 1_024, 8_181, 8_192, 32_506, 1_046_495,
        ];
        for &prompt_len in &required_lengths {
            for save_pre_end in [false, true] {
                let mut start = 0usize;
                let mut saved_pre = None;
                let mut widths = Vec::new();
                while start < prompt_len {
                    let (take, save_after) = plan_next_prompt_tile_with_buckets(
                        start,
                        prompt_len,
                        1_024,
                        save_pre_end && saved_pre.is_none(),
                        true,
                    );
                    assert!(take >= 1 && start + take <= prompt_len, "len={prompt_len}");
                    assert!(
                        take == 1_024 || CANONICAL_PREFILL_TAIL_BUCKETS.contains(&take),
                        "len={prompt_len} emitted non-canonical width {take}"
                    );
                    if take >= 32 {
                        assert_eq!(start % 16, 0, "wide tile {take} unaligned start={start}");
                        assert_eq!(take % 16, 0, "wide tile {take} not multiple of 16");
                        assert_eq!(
                            (start / 16) % 2,
                            0,
                            "fresh-prompt wide tile {take} at {start} must keep state_parity=0"
                        );
                    } else {
                        assert!(
                            CANONICAL_SHORT_PREFILL_BUCKETS.contains(&(take as u32)),
                            "short tile {take} not in canonical short buckets"
                        );
                    }
                    if save_after {
                        assert!(saved_pre.is_none(), "at most one pre-end save per prompt");
                        let pre = start + take;
                        assert!(pre > 0 && pre < prompt_len);
                        saved_pre = Some(pre);
                    }
                    widths.push(take);
                    start += take;
                }
                assert_eq!(start, prompt_len, "exact token coverage for len={prompt_len}");
                assert_eq!(widths.iter().sum::<usize>(), prompt_len);
                if save_pre_end && prompt_len > PRE_END_TAIL_THRESHOLD && prompt_len != 1_024 {
                    assert!(
                        saved_pre.is_some(),
                        "len={prompt_len} must save a strictly pre-end READ checkpoint"
                    );
                } else {
                    assert_eq!(saved_pre, None, "len={prompt_len} save_pre_end={save_pre_end}");
                }
            }
        }

        // Exact expected decompositions on key live lengths (save_pre_end = true):
        let decompose = |len: usize| -> (Vec<usize>, Option<usize>) {
            let mut start = 0usize;
            let mut saved = None;
            let mut out = Vec::new();
            while start < len {
                let (take, save_after) =
                    plan_next_prompt_tile_with_buckets(start, len, 1_024, saved.is_none(), true);
                if save_after {
                    saved = Some(start + take);
                }
                out.push(take);
                start += take;
            }
            (out, saved)
        };
        assert_eq!(decompose(1), (vec![1], None));
        assert_eq!(decompose(7), (vec![4, 1, 1, 1], None));
        assert_eq!(decompose(63), (vec![32, 16, 4, 4, 4, 1, 1, 1], Some(62)));
        assert_eq!(decompose(64), (vec![32, 32], Some(32)));
        assert_eq!(decompose(65), (vec![64, 1], Some(64)));
        assert_eq!(decompose(512), (vec![256, 256], Some(256)));
        assert_eq!(decompose(1_009), (vec![512, 256, 128, 64, 32, 16, 1], Some(1_008)));
        assert_eq!(decompose(1_024), (vec![1_024], None));
        assert_eq!(
            decompose(8_181),
            (
                vec![1024, 1024, 1024, 1024, 1024, 1024, 1024, 512, 256, 128, 64, 32, 16, 4, 1],
                Some(8_180),
            )
        );
        assert_eq!(decompose(8_192), (vec![1024; 8], Some(7_168)));

        // Exhaustive check over 1..=2,060 AND unaligned multi-turn resumptions (start = 1..32).
        for prompt_len in 1usize..=2_060 {
            let mut start = 0usize;
            let mut saved = None;
            while start < prompt_len {
                let (take, save_after) = plan_next_prompt_tile_with_buckets(
                    start,
                    prompt_len,
                    1_024,
                    saved.is_none(),
                    true,
                );
                assert!(take == 1_024 || CANONICAL_PREFILL_TAIL_BUCKETS.contains(&take));
                if take >= 32 {
                    assert_eq!(start % 16, 0);
                }
                if save_after {
                    saved = Some(start + take);
                }
                start += take;
            }
            assert_eq!(start, prompt_len);
        }
        for init_start in [1usize, 7, 15, 16, 63, 65, 1_009, 1_020] {
            for extra in [1usize, 3, 4, 15, 16, 33, 64, 513, 1_050] {
                let prompt_len = init_start + extra;
                let mut start = init_start;
                let mut saved = None;
                while start < prompt_len {
                    let (take, save_after) = plan_next_prompt_tile_with_buckets(
                        start,
                        prompt_len,
                        1_024,
                        saved.is_none(),
                        true,
                    );
                    assert!(take == 1_024 || CANONICAL_PREFILL_TAIL_BUCKETS.contains(&take));
                    if take >= 32 {
                        assert_eq!(
                            start % 16,
                            0,
                            "unaligned resume init={init_start} extra={extra} emitted wide tile {take} at {start}"
                        );
                    }
                    if save_after {
                        saved = Some(start + take);
                    }
                    start += take;
                }
                assert_eq!(start, prompt_len);
            }
        }
    }

    #[test]
    fn masked_prefill_default_covers_odd_prompts_without_advancing_past_the_end() {
        let mask = parse_mask_tail(None, true).unwrap();
        for (len, tail) in [(1_009, 1_009), (8_181, 1_013), (8_192, 1_024), (32_506, 762)] {
            let mut pos = 0;
            while pos < len {
                let (take, save) = plan_prompt_tile(pos, len, 1_024, false, true, mask, None);
                assert_eq!(take, if len - pos > 1_024 { 1_024 } else { tail });
                assert!(!save);
                pos += take;
            }
            assert_eq!(pos, len);
        }
        // Explicitly disabling masking still permits the legacy tail buckets.
        assert_eq!(plan_prompt_tile(0, 1_009, 1_024, false, true, parse_mask_tail(Some("0"), true).unwrap(), None), (512, false));
    }

    #[test]
    fn a_masked_prompt_beside_a_resident_narrow_width_runs_no_third_width() {
        let tiles = |len: usize, rest: Option<usize>, save: bool| {
            let (mut pos, mut saved, mut taken) = (0, None, Vec::new());
            while pos < len {
                let (take, save_after) = plan_prompt_tile(pos, len, 4_096, save && saved.is_none(), true, true, rest);
                assert!(take > 0 && take <= len - pos);
                pos += take;
                taken.push(take);
                if save_after {
                    assert!(saved.replace(pos).is_none() && pos < len);
                }
            }
            (taken, saved)
        };
        for (len, want) in [
            (4_097, vec![4_096, 1]),
            (5_121, vec![4_096, 1_024, 1]),
            (6_144, vec![4_096, 1_024, 1_024]),
            (8_181, vec![4_096, 1_024, 1_024, 1_024, 1_013]),
            (8_192, vec![4_096, 4_096]),
            (12_000, vec![4_096, 4_096, 1_024, 1_024, 1_024, 736]),
        ] {
            // Without a checkpoint and with one: the same tiles, and the checkpoint before the last.
            assert_eq!(tiles(len, Some(1_024), false), (want.clone(), None), "{len}");
            assert_eq!(tiles(len, Some(1_024), true), (want.clone(), Some(len - want[want.len() - 1])), "{len}");
        }
        // Every length: full tiles, then resident narrow ones, then at most one padded tile.
        for len in (4_097..=12_288).step_by(61).chain([250_000, 262_144]) {
            let (taken, _) = tiles(len, Some(1_024), false);
            let narrow = taken.iter().position(|&t| t != 4_096).unwrap_or(taken.len());
            let rest = &taken[narrow..];
            assert_eq!(taken.iter().sum::<usize>(), len);
            assert!(rest.len() <= 4 && rest.iter().rev().skip(1).all(|&t| t == 1_024) && rest.last().is_none_or(|&t| t <= 1_024), "{len}: {taken:?}");
        }
        // Without a resident narrow width the rest still takes its largest power of two.
        assert_eq!(tiles(8_181, None, false).0, vec![4_096, 2_048, 1_024, 1_013]);
    }

    #[test]
    fn masked_prefill_scheduler_and_strict_admission() {
        for automatic in [false, true] {
            assert_eq!(parse_mask_tail(None, automatic), Ok(automatic));
            assert_eq!(parse_mask_tail(Some("0"), automatic), Ok(false));
            assert_eq!(parse_mask_tail(Some("1"), automatic), Ok(true));
        }
        for bad in ["", " 0", "true", "false", "2", "-1"] {
            assert!(parse_mask_tail(Some(bad), true).is_err());
        }
        for len in [1009, 8181, 32506, 32768] {
            for resume in 0..32 {
                let mut pos = resume;
                let mut wide_tails = 0;
                while pos < len {
                    let (take, save) = plan_prompt_tile(pos, len, 1024, false, true, true, None);
                    assert!(!save && take > 0 && take <= 1024);
                    if take > 16 {
                        assert_eq!(pos % 16, 0);
                        wide_tails += usize::from(take < 1024);
                    }
                    pos += take;
                }
                assert_eq!(pos, len);
                assert!(wide_tails <= 1);
            }
        }
    }

    #[test]
    fn prefill_buckets_nano_1card_and_flash_4card_exact_parity_prefix_and_mtp3() {
        /// Strict 1..=4 stage cluster mock enforcing contiguous token coverage, exact online MTP
        /// priming lockstep, READ-only checkpoints, and recording every dispatched tile width.
        struct BucketStage {
            rank: usize,
            world_size: usize,
            vocab: usize,
            row_bytes: usize,
            rx_buf: Arc<Mutex<Vec<u8>>>,
            tx_buf: Arc<Mutex<Vec<u8>>>,
            lane_hist: Vec<Vec<(i32, bool)>>,
            lane_had_write: Vec<bool>,
            checkpoints: Vec<BTreeMap<u64, Vec<(i32, bool)>>>,
            pending_base: Vec<u64>,
            pending_rows: Vec<usize>,
            mtp_pos: Vec<u64>,
            seen_tiles: Arc<Mutex<Vec<(usize, u64, u32)>>>,
        }
        impl BucketStage {
            fn next_tok(&self, hist: &[(i32, bool)]) -> i32 {
                const READ_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
                const WRITE_SALT: u64 = 0xBF58_476D_1CE4_E5B9;
                let mut h = 0x243F_6A88_85A3_08D3u64;
                for (i, &(tok, written)) in hist.iter().enumerate() {
                    let salt = if written { WRITE_SALT } else { READ_SALT };
                    h = h
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(((tok as u64) ^ salt).wrapping_add(i as u64 + 1));
                }
                ((h % (self.vocab as u64 - 2)) + 2) as i32
            }

            fn logits_row(&self, hist: &[(i32, bool)]) -> Vec<f32> {
                let win = self.next_tok(hist) as usize;
                let mut row = vec![-2.0f32; self.vocab];
                row[win] = 4.0;
                row[(win + 1) % self.vocab] = 3.5;
                row
            }
        }
        impl CardStageBackend for BucketStage {
            fn hbm_used_bytes(&self) -> u64 {
                72 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(
                    HBM_BASE + HBM_GUARD_BYTES + 4096,
                    0,
                    0,
                    rows as u64 * self.row_bytes as u64,
                )
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(
                    HBM_BASE + HBM_GUARD_BYTES + (64 << 20),
                    1,
                    0,
                    rows as u64 * self.row_bytes as u64,
                )
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                Ok(self.exec_tile_with_logits(input_tokens, tile, false)?.0)
            }
            fn exec_tile_with_logits(
                &mut self,
                input_tokens: &[i32],
                tile: TileArgs,
                want_logits: bool,
            ) -> Result<(Option<i32>, Vec<f32>), String> {
                let rows = tile.active_rows as usize;
                self.seen_tiles
                    .lock()
                    .unwrap()
                    .push((self.rank, tile.start_pos, tile.active_rows));
                if self.lane_hist[tile.lane].len() as u64 != tile.start_pos {
                    return Err(format!(
                        "stage {} tile gap/overlap: live {} != start_pos {}",
                        self.rank,
                        self.lane_hist[tile.lane].len(),
                        tile.start_pos
                    ));
                }
                let is_first = self.rank == 0;
                let is_last = self.rank + 1 == self.world_size;
                let (trunk_toks, mtp_prime_toks): (&[i32], &[i32]) = if !is_first && is_last {
                    (&[], input_tokens)
                } else if is_first && is_last && input_tokens.len() == rows + 1 {
                    (&input_tokens[..rows], &input_tokens[1..rows + 1])
                } else {
                    (input_tokens, &[])
                };
                if is_first && trunk_toks.len() != rows {
                    return Err(format!(
                        "stage 0 tile expected {rows} trunk tokens, got {}",
                        trunk_toks.len()
                    ));
                }
                let base = self.pending_base[tile.lane];
                if tile.start_pos >= base {
                    self.pending_rows[tile.lane] = (tile.start_pos - base) as usize;
                } else {
                    self.pending_base[tile.lane] = tile.start_pos;
                    self.pending_rows[tile.lane] = 0;
                }
                for r in 0..rows {
                    let off = r * self.row_bytes;
                    let tok = if is_first {
                        trunk_toks[r]
                    } else {
                        let rx = self.rx_buf.lock().unwrap();
                        i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                    };
                    if !is_last {
                        let mut tx = self.tx_buf.lock().unwrap();
                        tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                    }
                    self.lane_hist[tile.lane].push((tok, false));
                }
                self.pending_rows[tile.lane] += rows;
                if is_last && !mtp_prime_toks.is_empty() {
                    let n_prime = mtp_prime_toks.len();
                    if n_prime > rows {
                        return Err(format!("mtp_prime_toks len {n_prime} > rows {rows}"));
                    }
                    let new_mtp_pos = tile.start_pos + n_prime as u64;
                    self.mtp_pos[tile.lane] = self.mtp_pos[tile.lane].max(new_mtp_pos);
                    // Retain unprimed tail (at least last row), matching `DirectStageBackend`.
                    let kept = (rows - n_prime).max(1);
                    let h_start = (tile.start_pos + rows as u64).saturating_sub(kept as u64);
                    self.pending_base[tile.lane] = h_start;
                    self.pending_rows[tile.lane] = kept;
                }
                if is_last {
                    let tok = self.next_tok(&self.lane_hist[tile.lane]);
                    let lg = if want_logits {
                        self.logits_row(&self.lane_hist[tile.lane])
                    } else {
                        Vec::new()
                    };
                    Ok((Some(tok), lg))
                } else {
                    Ok((None, Vec::new()))
                }
            }
            fn exec_step(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                snap: bool,
            ) -> Result<Vec<i32>, String> {
                Ok(self.exec_step_with_logits(input_tokens, slices, snap, false)?.0)
            }
            fn exec_step_with_logits(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
                want_logits: bool,
            ) -> Result<(Vec<i32>, Vec<f32>), String> {
                let is_first = self.rank == 0;
                let is_last = self.rank + 1 == self.world_size;
                let mut out = Vec::new();
                let mut logits = Vec::new();
                let mut cur = 0usize;
                for s in slices {
                    self.lane_had_write[s.lane] = true;
                    let rows = s.row_count as usize;
                    let base = self.pending_base[s.lane];
                    if s.start_pos >= base {
                        self.pending_rows[s.lane] = (s.start_pos - base) as usize;
                    } else {
                        self.pending_base[s.lane] = s.start_pos;
                        self.pending_rows[s.lane] = 0;
                    }
                    for r in 0..rows {
                        let off = (cur + r) * self.row_bytes;
                        let tok = if is_first {
                            input_tokens[cur + r]
                        } else {
                            let rx = self.rx_buf.lock().unwrap();
                            i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                        };
                        if !is_last {
                            let mut tx = self.tx_buf.lock().unwrap();
                            tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                        }
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_hist[s.lane].truncate(pos);
                        self.lane_hist[s.lane].push((tok, true));
                        if is_last {
                            out.push(self.next_tok(&self.lane_hist[s.lane]));
                            if want_logits {
                                logits.extend(self.logits_row(&self.lane_hist[s.lane]));
                            }
                        }
                    }
                    self.pending_rows[s.lane] += rows;
                    cur += rows;
                }
                Ok((out, logits))
            }
            fn mtp_draft(
                &mut self,
                lane: usize,
                prime_tokens: &[i32],
                anchor_pos: u64,
                anchor_token: i32,
                depth: usize,
                _eos: &[i32],
                _sample: Option<DraftSampleSpec>,
            ) -> Result<Vec<i32>, String> {
                if depth == 0 {
                    self.mtp_pos[lane] = anchor_pos;
                    return Ok(Vec::new());
                }
                let base = self.pending_base[lane];
                let anchor_h_pos = anchor_pos - 1;
                if anchor_h_pos < base {
                    return Err(format!("anchor_h_pos {anchor_h_pos} < base {base}"));
                }
                let anchor_idx = (anchor_h_pos - base) as usize;
                if anchor_idx >= self.pending_rows[lane] {
                    return Err(format!(
                        "missing h for pos {anchor_h_pos}: base={base} avail={}",
                        self.pending_rows[lane]
                    ));
                }
                if prime_tokens.len() > anchor_idx {
                    return Err(format!(
                        "prime_tokens len {} > anchor_idx {anchor_idx}",
                        prime_tokens.len()
                    ));
                }
                let mut sim = self.lane_hist[lane][..anchor_pos as usize].to_vec();
                sim.push((anchor_token, true));
                let mut drafts = Vec::with_capacity(depth);
                for _ in 0..depth {
                    let t = self.next_tok(&sim);
                    drafts.push(t);
                    sim.push((t, true));
                }
                self.mtp_pos[lane] = anchor_pos - 1;
                let drop_rows = (anchor_pos - base) as usize;
                self.pending_rows[lane] = self.pending_rows[lane].saturating_sub(drop_rows);
                self.pending_base[lane] = anchor_pos;
                Ok(drafts)
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_hist[lane].clear();
                self.lane_had_write[lane] = false;
                self.checkpoints[lane].clear();
                self.pending_base[lane] = 0;
                self.pending_rows[lane] = 0;
                self.mtp_pos[lane] = 0;
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_hist[lane].truncate(accepted_pos as usize);
                self.mtp_pos[lane] = accepted_pos.saturating_sub(1);
                if accepted_pos >= self.pending_base[lane] {
                    self.pending_rows[lane] = (accepted_pos - self.pending_base[lane]) as usize;
                } else {
                    self.pending_base[lane] = accepted_pos;
                    self.pending_rows[lane] = 0;
                }
                Ok(())
            }
            fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                if self.lane_had_write[lane] {
                    return Err(format!("stage {}: checkpoint saved after WRITING step", self.rank));
                }
                if self.lane_hist[lane].len() as u64 != pos {
                    return Err(format!(
                        "stage {} lane {lane} pos mismatch: live {} != requested {pos}",
                        self.rank,
                        self.lane_hist[lane].len()
                    ));
                }
                self.checkpoints[lane].insert(pos, self.lane_hist[lane].clone());
                prune_checkpoint_keys(&mut self.checkpoints[lane], MAX_LANE_READ_CHECKPOINTS);
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let saved = self.checkpoints[lane]
                    .get(&pos)
                    .cloned()
                    .ok_or_else(|| format!("stage {} missing checkpoint {pos}", self.rank))?;
                self.checkpoints[lane].retain(|&k, _| k <= pos);
                self.lane_hist[lane] = saved;
                self.lane_had_write[lane] = false;
                self.pending_base[lane] = pos;
                self.pending_rows[lane] = 0;
                self.mtp_pos[lane] = pos.saturating_sub(1);
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let make_cluster = |world_size: usize, seen_tiles: Arc<Mutex<Vec<(usize, u64, u32)>>>| -> CardCluster {
            let pci_csv = if world_size == 1 {
                "19:00.0"
            } else {
                "19:00.0,1a:00.0,43:00.0,44:00.0"
            };
            let addrs = parse_pci_list(pci_csv).unwrap();
            let row_bytes = 16usize;
            let max_slot = row_bytes * 1_024;
            let (rings, per_rank) = if world_size == 1 {
                (Vec::new(), vec![(BTreeMap::new(), BTreeMap::new())])
            } else {
                build_chain_rings(world_size, 2, max_slot).unwrap()
            };
            let mut launched = Vec::with_capacity(world_size);
            for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
                let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
                let spec = WorkerOpenSpec {
                    rank,
                    world_size,
                    pci,
                    accel_index: rank as u32,
                    module_id: Some(rank as u8),
                    block_start: rank * 12,
                    block_end: (rank + 1) * 12,
                    has_embedding: rank == 0,
                    has_vision: false,
                    has_final_head: rank + 1 == world_size,
                    has_drafter: rank + 1 == world_size,
                    max_ctx: 1_048_576,
                    lanes: 1,
                    max_step_rows: 8,
                    tile_rows: 1_024,
                    border_token_bytes: row_bytes as u64,
                    planned_hbm_bytes: 72 << 30,
                    transport_kind: if world_size == 1 {
                        TransportKind::SingleCard
                    } else {
                        TransportKind::HostMemory
                    },
                    allow_network_firmware: false,
                    ring_slots: 2,
                    max_slot_bytes: max_slot,
                    kv_format_tag: 0,
                    indexer_format_tag: 0,
                    vision_max_patches: 0,
                    model_dir: PathBuf::from("/model"),
                    kernels_dir: PathBuf::from("/kernels"),
                };
                let st = Arc::clone(&seen_tiles);
                let handle = std::thread::spawn(move || {
                    let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                    let rx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                    let tx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                    let io = SimIo { rx_buf: Arc::clone(&rx), tx_buf: Arc::clone(&tx) };
                    let backend = BucketStage {
                        rank,
                        world_size,
                        vocab: 64,
                        row_bytes,
                        rx_buf: rx,
                        tx_buf: tx,
                        lane_hist: vec![Vec::new()],
                        lane_had_write: vec![false],
                        checkpoints: vec![BTreeMap::new()],
                        pending_base: vec![0],
                        pending_rows: vec![0],
                        mtp_pos: vec![0],
                        seen_tiles: st,
                    };
                    if world_size == 1 {
                        serve_card_worker(
                            &mut child_sock,
                            &open,
                            "nano-bucket-test",
                            backend,
                            crate::engine::nemochonk::cards::transport::SingleCardTransport::new(),
                        )
                    } else {
                        let transport = HostMemoryTransport::new(
                            CardRank(rank),
                            world_size,
                            Duration::from_secs(5),
                            io,
                            tx_map,
                            rx_map,
                        );
                        serve_card_worker(
                            &mut child_sock,
                            &open,
                            "flash-bucket-test",
                            backend,
                            transport,
                        )
                    }
                });
                launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
            }
            CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap()
        };

        let run_one = |c: &mut CardCluster,
                       p: &mut PrefixTracker,
                       cfg: SchedulerConfig,
                       prompt: Vec<i32>,
                       params: GenParams|
         -> GenReport {
            let out = Arc::new(Mutex::new(None::<GenReport>));
            let oc = Arc::clone(&out);
            let job = LaneJob {
                id: 1,
                prompt,
                params,
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        *oc.lock().unwrap() = Some(d.report.unwrap());
                    }
                }),
            };
            serve_single_with_prefix(c, &mut NullDrafter, cfg, job, p).unwrap();
            let rep = out.lock().unwrap().take().unwrap();
            rep
        };

        // A number past the drafter's depth ends the request with the range, and the pipeline goes on.
        for n in [4, 16] {
            let mut c = make_cluster(1, Arc::new(Mutex::new(Vec::new())));
            let cfg = SchedulerConfig::for_cluster(1, 1_048_576, 1_024, 1).with_builtin_mtp(3, 0);
            let said = Arc::new(Mutex::new(None));
            let to = Arc::clone(&said);
            let job = LaneJob {
                id: 1,
                prompt: vec![3; 40],
                params: GenParams { max_new: 4, draft_tokens: DraftTokens::Fixed(n), ..GenParams::default() },
                images: None,
                audio: None,
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |o| {
                    if let LaneOut::Done(d) = o {
                        *to.lock().unwrap() = Some(d.report);
                    }
                }),
            };
            serve_single_with_prefix(&mut c, &mut NullDrafter, cfg, job, &mut PrefixTracker::new(1, 1_024)).unwrap();
            assert!(said.lock().unwrap().take().unwrap().unwrap_err().contains("1 to 3"));
        }

        let test_lengths = [
            1usize, 7, 63, 64, 65, 511, 512, 1_009, 1_024, 8_181, 8_192, 32_506, 32_768,
        ];
        for (world_size, mask) in [(1usize, false), (4, false), (1, true), (4, true)] {
            let seen_b = Arc::new(Mutex::new(Vec::new()));
            let seen_u = Arc::new(Mutex::new(Vec::new()));
            let mut cluster_b = make_cluster(world_size, Arc::clone(&seen_b));
            let mut cluster_u = make_cluster(world_size, Arc::clone(&seen_u));

            let mut cfg_b = SchedulerConfig::for_cluster(1, 1_048_576, 1_024, world_size)
                .with_builtin_mtp(3, 0)
                .with_prefill_buckets(true);
            cfg_b.mask_tail = mask;
            cfg_b.vocab_size = 64;
            let mut cfg_u = SchedulerConfig::for_cluster(1, 1_048_576, 1_024, world_size)
                .with_builtin_mtp(3, 0)
                .with_prefill_buckets(false);
            cfg_u.vocab_size = 64;

            for &len in &test_lengths {
                let prompt: Vec<i32> = (0..len)
                    .map(|i| ((i.wrapping_mul(11) + 5) % 60 + 2) as i32)
                    .collect();
                let mut prefix_b = PrefixTracker::new(1, 1_024);
                let mut prefix_u = PrefixTracker::new(1, 1_024);

                let greedy_mtp = GenParams {
                    max_new: 8,
                    stop_on_eos: false,
                    spec_k: Some(3),
                    cache_prompt: true,
                    ..GenParams::default()
                };
                let greedy_k0 = GenParams {
                    spec_k: Some(0),
                    ..greedy_mtp.clone()
                };
                let sampled_k0 = GenParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    seed: 42,
                    spec_k: Some(0),
                    ..greedy_mtp.clone()
                };

                // 1. Bucketed MTP-3 vs unbucketed MTP-3 must match token-for-token!
                let rb = run_one(&mut cluster_b, &mut prefix_b, cfg_b, prompt.clone(), greedy_mtp.clone());
                let ru = run_one(&mut cluster_u, &mut prefix_u, cfg_u, prompt.clone(), greedy_mtp.clone());
                assert_eq!(
                    rb.generated_tokens, ru.generated_tokens,
                    "world={world_size} len={len}: bucketed vs unbucketed MTP-3 mismatch"
                );

                // 2. Exact repeat under K=0 must reuse pre-end checkpoint (when len > 32 && len != 1024)
                //    and match MTP-3 token-for-token!
                let rb_rep = run_one(&mut cluster_b, &mut prefix_b, cfg_b, prompt.clone(), greedy_k0.clone());
                assert_eq!(
                    rb_rep.generated_tokens, rb.generated_tokens,
                    "world={world_size} len={len}: K=0 cached repeat mismatch"
                );
                if len > PRE_END_TAIL_THRESHOLD && len != 1_024 {
                    assert!(
                        rb_rep.reused_tokens > 0 && rb_rep.reused_tokens < len as u64,
                        "world={world_size} len={len}: expected pre-end reuse, got {}",
                        rb_rep.reused_tokens
                    );
                }

                // 3. Multi-turn extension (+37 tokens, testing unaligned start_pos alignment!)
                if len == 1_009 || len == 8_181 || len == 65 {
                    let mut turn2 = prompt.clone();
                    turn2.extend((0..37).map(|i| ((i * 7 + 13) % 60 + 2) as i32));
                    let rt2_b = run_one(&mut cluster_b, &mut prefix_b, cfg_b, turn2.clone(), greedy_mtp.clone());
                    let rt2_u = run_one(&mut cluster_u, &mut prefix_u, cfg_u, turn2.clone(), greedy_mtp.clone());
                    assert_eq!(rt2_b.reused_tokens, len as u64);
                    assert_eq!(
                        rt2_b.generated_tokens, rt2_u.generated_tokens,
                        "world={world_size} len={len}: Turn 2 mismatch"
                    );
                }

                // 4. Seeded host-picked sampling on last canonical tile (`len = 7, 65, 1_009`)
                if len == 7 || len == 65 || len == 1_009 {
                    let mut sp_b = PrefixTracker::new(1, 1_024);
                    let mut sp_u = PrefixTracker::new(1, 1_024);
                    let sb = run_one(&mut cluster_b, &mut sp_b, cfg_b, prompt.clone(), sampled_k0.clone());
                    let su = run_one(&mut cluster_u, &mut sp_u, cfg_u, prompt.clone(), sampled_k0.clone());
                    assert_eq!(
                        sb.generated_tokens, su.generated_tokens,
                        "world={world_size} len={len}: seeded sampled mismatch"
                    );
                }
            }

            // Wire lengths are logical in masked mode. Every wide tile starts a fresh GDP chunk.
            let tiles = seen_b.lock().unwrap();
            assert!(!tiles.is_empty());
            for &(rank, start_pos, active_rows) in tiles.iter() {
                let w = active_rows as usize;
                assert!(
                    (mask && (1..=1024).contains(&w)) || w == 1_024 || CANONICAL_PREFILL_TAIL_BUCKETS.contains(&w),
                    "world={world_size} stage={rank} pos={start_pos} dispatched non-canonical width {w}"
                );
                if w > 16 {
                    assert_eq!(
                        start_pos % 16,
                        0,
                        "world={world_size} stage={rank} wide tile {w} at unaligned pos={start_pos}"
                    );
                }
            }

            cluster_b.close_all().unwrap();
            cluster_u.close_all().unwrap();
        }
    }

    fn pacing_lane(id: u64, drafts: Option<Vec<i32>>, max_new: u64) -> Option<ActiveLane> {
        let prompt = vec![10, 11, 12, 13];
        Some(ActiveLane {
            job: LaneJob {
                id,
                prompt: prompt.clone(),
                params: GenParams {
                    spec_k: Some(3),
                    max_new,
                    stop_on_eos: true,
                    cache_prompt: false,
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(|_| {}),
            },
            exclusive: false,
            host_report: Default::default(),
            started_at: Instant::now(),
            first_token_at: Some(Instant::now()),
            prompt_injected: prompt.len(),
            observers: observations::Started::None,
            prompt_committed: prompt.len(),
            reused_tokens: 0,
            prefix_lcp: 0,
            in_flight: 0,
            draft_in_flight: false,
            draft_started_at: None,
            unread: None,
            grouped: waves::LaneSet::default(),
            pending_drafts: drafts,
            committed_pos: prompt.len() as u64,
            committed_tokens: prompt.clone(),
            last_token: Some(14),
            history: prompt.clone(),
            mtp_primed_until: 3,
            lookup: SuffixLookup::new(&prompt),
            lookup_step: false,
            steps: LaneSteps::default(),
            emitted_tokens: vec![14],
            picker: None,
            forks: Vec::new(),
            lane_error: None,
            had_rollback: false,
            launches: 1,
            drafted_total: 0,
            accepted_total: 0,
            cancelling: false,
            finished: false,
            end_told: None,
            hit_eos: false,
            pending_rollback: None,
            saved_prompt_checkpoint: None,
            saved_pre_end_pos: None,
            saved_boundary: None,
            suppress_pre_end_split: false,
            image_digests: Vec::new(),
            image_start_positions: Vec::new(),
            vision_report: None,
        })
    }

    #[test]
    fn cohort_pacing_respects_spread_with_wave_packing_and_interleave() {
        use crate::engine::multi_card::lane_spread::{EntryPace, LaneSpread};
        let lanes: Vec<_> = (0..72)
            .map(|i| {
                // The representative of the high group only has an anchor. Its
                // peers still have drafts, so the group as a whole must verify.
                pacing_lane(i, Some(if i == 68 { vec![] } else { vec![20, 21, 22] }), 64)
            })
            .collect();
        let mut pace = EntryPace::default();
        pace.note_step(12_000.0);
        pace.note_draft(6_000.0);
        pace.entered(0, 100_000);
        for (stages, setting, enabled) in [
            (4, Some("0"), false),
            (4, None, false),
            (1, None, false),
            (4, Some("1"), true),
        ] {
            let spread = LaneSpread::parse(setting).unwrap();
            assert_eq!(spread.is_on(), enabled);
            let mut cfg = SchedulerConfig::for_cluster(lanes.len(), 4096, 1024, stages)
                .with_builtin_mtp(3, 0)
                .with_lane_spread(spread.is_on());
            cfg.packed_step = true;
            cfg.wave_pack = true;
            cfg.prefill_interleave = stages == 1;
            let mut groups = waves::Cohorts::decoding(&lanes, &cfg, stages, 4).unwrap();
            // A clock can exist for ungrouped waves even with spread off.
            if !enabled {
                assert_eq!(groups.next_paced(68, Some(&pace), 105_000), (Some(68), None));
                continue;
            }
            // Starting above bit 63 must wrap to the only unheld group.
            assert_eq!(groups.next_paced(68, Some(&pace), 105_000), (Some(0), None));
            for lane in 0..4 {
                groups.take(lane);
            }
            assert_eq!(groups.next_paced(68, Some(&pace), 105_000), (None, Some(10_000)));
            assert_eq!(groups.next_paced(68, Some(&pace), 115_000), (Some(68), None));
        }
    }

    #[test]
    fn empty_draft_anchor_only_cohort_is_not_paced_by_entry_pace() {
        let mut cfg = SchedulerConfig::for_cluster(8, 4096, 1024, 4)
            .with_builtin_mtp(3, 0)
            .with_lane_spread(true);
        cfg.packed_step = true;
        cfg.wave_pack = true;
        cfg.batched_draft = true;

        let mut pace = crate::engine::multi_card::lane_spread::EntryPace::default();
        pace.note_step(1e12);
        pace.note_draft(1e12);
        assert_eq!(pace.gap_us(), crate::engine::multi_card::lane_spread::MAX_GAP_US);
        pace.entered(0, 100_000);

        // 1. Exact #1453 fixture: four-stage, eight-lane load with the preceding cohort (0, 1)
        //    finished and every remaining ready lane carrying an empty draft reply Some(Vec::new()).
        let mut remaining_empty = vec![None, None];
        for id in 2..8 {
            remaining_empty.push(pacing_lane(id, Some(Vec::new()), 64));
        }
        let mut all_empty =
            waves::Cohorts::decoding(&remaining_empty, &cfg, 4, 4).expect("6 remaining lanes group");
        assert_eq!(all_empty.next_paced(2, Some(&pace), 105_000), (Some(2), None));
        all_empty.take(2);
        assert_eq!(all_empty.next_paced(2, Some(&pace), 105_000), (Some(3), None));

        // Preserve no-reply (None) vs empty-reply (Some(Vec::new())) for draft issuing:
        // lanes without a reply (None) issue drafts first instead of joining an anchor-only peer.
        let mixed_issue = vec![
            None,
            None,
            pacing_lane(2, None, 64),
            pacing_lane(3, Some(Vec::new()), 64),
            pacing_lane(4, Some(Vec::new()), 64),
            pacing_lane(5, Some(Vec::new()), 64),
            pacing_lane(6, Some(Vec::new()), 64),
            pacing_lane(7, Some(Vec::new()), 64),
        ];
        let mut issue_first = waves::Cohorts::decoding(&mixed_issue, &cfg, 4, 4).unwrap();
        assert_eq!(issue_first.next_paced(2, Some(&pace), 105_000), (Some(2), None));
        issue_first.take(2);
        // Only lane 2 (no reply yet) was admitted from pair (2, 3); lane 3 (empty reply) waits for verify.
        assert_eq!(issue_first.next_paced(2, Some(&pace), 105_000), (Some(4), None));

        // 2. Mixed cohorts: anchor-only pair (2, 3) and zero-capacity pair (4, 5) enter immediately,
        //    while nonempty verify pair (6, 7) remains paced after cohort 0's recent entry.
        let lanes = vec![
            pacing_lane(0, Some(vec![20, 21, 22]), 64),
            pacing_lane(1, Some(vec![20, 21, 22]), 64),
            pacing_lane(2, Some(Vec::new()), 64),
            pacing_lane(3, Some(Vec::new()), 64),
            // max_new == 1 with 1 emitted token already -> would be finished; max_new == 2 with 1 emitted
            // token leaves draft_capacity == 0, so zero draft tokens actually enter the verify.
            pacing_lane(4, Some(vec![20, 21, 22]), 2),
            pacing_lane(5, Some(vec![20, 21, 22]), 2),
            pacing_lane(6, Some(vec![20, 21, 22]), 64),
            pacing_lane(7, Some(vec![20, 21, 22]), 64),
        ];
        let mut groups = waves::Cohorts::decoding(&lanes, &cfg, 4, 4).expect("8 lanes form 4 pairs");
        assert_eq!(groups.next_paced(2, Some(&pace), 105_000), (Some(2), None));
        groups.take(2);
        assert_eq!(groups.next_paced(2, Some(&pace), 105_000), (Some(3), None));
        groups.take(3);
        assert_eq!(groups.next_paced(4, Some(&pace), 105_000), (Some(4), None));
        groups.take(4);
        assert_eq!(groups.next_paced(4, Some(&pace), 105_000), (Some(5), None));
        groups.take(5);
        assert_eq!(groups.next_paced(6, Some(&pace), 105_000), (Some(0), None));
        groups.take(0);
        groups.take(1);
        assert_eq!(groups.next_paced(6, Some(&pace), 105_000), (None, Some(95_000)));
    }

    mod mtp_prefix;
}
