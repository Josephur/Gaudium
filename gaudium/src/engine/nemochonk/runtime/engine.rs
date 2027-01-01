//! `GenEngine` implementation and alias planning entry point for NemoChonk.
//!
//! Bridges the N-card [`CardCluster`], generic [`NemoDrafter`] slot, and multi-user
//! [`serve_pipelined`] / [`serve_lane_feed`] scheduler to Gaudium's shared `GenEngine`
//! trait used by both the HTTP server and the CLI.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod commands;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use commands::{plan_commands, Commands};

use super::drafter::{DrafterKind, NemoDrafter, NullDrafter};
use super::scheduler::{
    prefill_buckets_from_env, serve_lane_feed_with_vision, serve_single_with_vision, PrefixTracker,
    SchedulerConfig, VisionRuntime, MASK_TAIL_ENV, PREFILL_BUCKETS_ENV,
};
use crate::engine::direct_close::Teardown;
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::direct_image::ImageLimits;
use crate::engine::direct_lanes::LanePace;
use crate::engine::mem_report::MemReport;
use crate::engine::multi_card::lane_spread::{LaneSpread, LANE_SPREAD_ENV};
use crate::engine::multi_card::telemetry::{reported_job, ReportedFeed};
#[cfg(test)]
use crate::engine::nemochonk::cards::decode_stage_join::packed::PACKED_MAX_ROWS;
use crate::engine::nemochonk::cards::decode_stage_join::packed::{
    parse_packed_step_env, PACKED_STEP_DEFAULT_ROWS, PACKED_STEP_ENV,
};
use crate::engine::nemochonk::cards::pci::{parse_pci_list, PciAddr};
use crate::engine::nemochonk::cards::placement::{
    BlockWorkspace, CardBudget, PlacementPlan, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::prefill_cache::{stage_pages, PrefillOptions};
use crate::engine::nemochonk::cards::stage_loader::{FormatSettings, NamedParts, StageFormats};
use crate::engine::nemochonk::cards::transport::{TransportConfig, TransportKind};
use crate::engine::nemochonk::cards::worker::CardCluster;
use crate::engine::nemochonk::experts::wide::{
    MAX_WIDE_MOE_ROWS, PREFILL_SLOT_H_ENV,
    SUPPORTED_PREFILL_SLOT_H, V2_MAX_WIDE_MOE_ROWS,
};
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::shared::prefix_cache::PrefixStats;
use crate::engine::shared::spec::SpecInfo;
use crate::engine::shared::config::Qwen3Config;
use crate::engine::{GenEngine, GenParams, GenReport, LaneFeed, LaneJob, LaneOut};
use crate::live_report::LiveReporter;
use crate::model_spec::ModelSpec;
use crate::vision::kept::KeptImages;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Default prefill tile width (rows) matching `DirectStageBackend`'s canonical prewarmed `T = 1,024`
/// wide prefill tiles (`prefill_cache::prewarm_hot_prefill_programs`).
pub const NEMOCHONK_TILE_ROWS: u32 = 1_024;

/// The older name of [`PREFILL_TILE_ENV`].
const PREFILL_ROWS_ENV: &str = "GAUDIUM_NEMO_PREFILL_ROWS";

/// The tile width asked for under either name.
// TODO(proof #1217): two names that ask for different widths are refused, neither is dropped.
fn tile_word(tile: Option<String>, rows: Option<String>) -> Result<Option<String>, String> {
    let asked = |v: Option<String>| v.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
    match (asked(tile), asked(rows)) {
        (Some(t), Some(r)) if t != r => {
            Err(format!("{PREFILL_TILE_ENV}={t} and {PREFILL_ROWS_ENV}={r} ask for different widths, set one of them"))
        }
        (t, r) => Ok(t.or(r)),
    }
}

fn tile_word_from_env() -> Result<Option<String>, String> {
    let read = |name: &str| {
        std::env::var_os(name).map(|v| v.into_string().map_err(|_| format!("{name} is not UTF-8"))).transpose()
    };
    tile_word(read(PREFILL_TILE_ENV)?, read(PREFILL_ROWS_ENV)?)
}

#[test]
fn both_names_of_the_tile_width_ask_for_one_width() {
    let word = |s: &str| Some(s.to_owned());
    for (tile, rows, asked) in [
        (None, None, None),
        (word(""), None, None),
        (word("2048"), None, word("2048")),
        (None, word(" 4096 "), word("4096")),
        (word("2048"), word("2048"), word("2048")),
    ] {
        assert_eq!(tile_word(tile, rows), Ok(asked));
    }
    assert!(tile_word(word("4096"), word("2048")).unwrap_err().contains("different widths"));
    assert!(parse_prefill_tile_policy(tile_word(None, word("2049")).unwrap().as_deref()).is_err());
}

/// Environment variable selecting opt-in large-tile MoE prefill width (`1024` default,
/// `2048` or `4096` opt-in, or `auto` for per-prompt adaptive tile width selection). Mixers and
/// dense FFN sub-chunk at `<= 1,024` rows while wide routed MoE processes all `T` rows in one
/// pass over the 512 experts.
pub const PREFILL_TILE_ENV: &str = "GAUDIUM_NEMO_PREFILL_TILE";
/// Supported fixed tile widths for [`PREFILL_TILE_ENV`]. `8,192` needs three more settings
/// ([`TileOptions::check_rows`](crate::engine::nemochonk::cards::prefill_cache::TileOptions::check_rows)).
pub const SUPPORTED_PREFILL_TILE_ROWS: [u32; 4] = [1_024, 2_048, 4_096, 8_192];
/// Maximum tile width selectable by `GAUDIUM_NEMO_PREFILL_TILE=auto`.
/// Live HL-225 sweeps showed `T = 4,096` regresses prefill (`-46%` on Nano due to multi-bucket
/// `prefill_cache` + `wide_moe_cache` command-page thrashing), so `auto` caps strictly at `2,048`
/// on multi-card clusters and stays at `1,024` on single-card Nano.
pub const AUTO_MAX_PREFILL_TILE_ROWS: u32 = 2_048;
/// Reserved command-page headroom for resident `decode_cache` + `mtp_cache` + kernel pages when
/// sizing `GAUDIUM_NEMO_PREFILL_TILE=auto` without pool pinning so bucket transitions never evict `wide_moe_cache`.
pub(crate) const AUTO_CACHE_RESERVE_PAGES: u64 = 5_120;
/// Environment variable enabling opt-in pool-aware prefill eviction (`0` default, `1` opt-in).
/// When `1`, `prefill_cache` proactively drops stale context buckets before compiling the next
/// bucket so `wide_moe_cache` and `decode_cache` suffer zero evictions, throttles `prepare_ahead`
/// before it can evict `wide_moe_cache`, and lets `GAUDIUM_NEMO_PREFILL_TILE=auto` size against
/// single-active-bucket command-page fit (`1 * prefill_p + all_moe_p + reserve <= pool_pages`).
pub const PREFILL_POOL_PIN_ENV: &str = "GAUDIUM_NEMO_PREFILL_POOL_PIN";
/// Reserved command-page headroom for `decode_cache` + `mtp_cache` + kernel pages when
/// `GAUDIUM_NEMO_PREFILL_POOL_PIN=1` pins `wide_moe_cache` and `decode_cache` in the 32,766-page pool.
pub const POOL_PIN_DECODE_RESERVE_PAGES: u64 = 2_048;

/// Parses [`PREFILL_POOL_PIN_ENV`], failing closed on any value outside `{0, 1}`.
// TODO(proof #1217): returns only Ok(false) for unset/empty/"0" and Ok(true) for "1".
pub fn parse_prefill_pool_pin(raw: Option<&str>) -> Result<bool, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(false);
    };
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!(
            "{PREFILL_POOL_PIN_ENV}={s:?} is unsupported; expected 0 or 1"
        )),
    }
}

/// Resolves [`PREFILL_POOL_PIN_ENV`] from the current environment (defaults to `false`).
pub fn resolve_prefill_pool_pin() -> Result<bool, String> {
    match std::env::var(PREFILL_POOL_PIN_ENV) {
        Ok(v) => parse_prefill_pool_pin(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!(
            "{PREFILL_POOL_PIN_ENV} contains invalid UTF-8; expected 0 or 1"
        )),
    }
}

/// Prefill tile selection policy parsed from [`PREFILL_TILE_ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillTilePolicy {
    /// Fixed wide tile width in `{1024, 2048, 4096}`.
    Fixed(u32),
    /// Per-prompt adaptive tile width based on unread prompt length, cluster `world_size`, and
    /// zero-thrashing command-page pool headroom.
    Auto,
}

impl PrefillTilePolicy {
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// Parses [`PREFILL_TILE_ENV`], failing closed on any value outside `{1024, 2048, 4096, 8192, auto}`.
// TODO(proof #1217): returns only Auto or Fixed(1024 | 2048 | 4096 | 8192).
pub fn parse_prefill_tile_policy(raw: Option<&str>) -> Result<PrefillTilePolicy, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(PrefillTilePolicy::Fixed(NEMOCHONK_TILE_ROWS));
    };
    if s.eq_ignore_ascii_case("auto") {
        return Ok(PrefillTilePolicy::Auto);
    }
    let parsed = s.parse::<u32>().map_err(|_| {
        format!("{PREFILL_TILE_ENV}={s:?} is invalid; expected one of 1024, 2048, 4096, 8192, auto")
    })?;
    if SUPPORTED_PREFILL_TILE_ROWS.contains(&parsed) {
        Ok(PrefillTilePolicy::Fixed(parsed))
    } else {
        Err(format!(
            "{PREFILL_TILE_ENV}={parsed} is unsupported; expected one of 1024, 2048, 4096, 8192, auto"
        ))
    }
}

/// Resolves [`PREFILL_TILE_ENV`] as a [`PrefillTilePolicy`] (defaults to `Fixed(1024)`).
pub fn resolve_prefill_tile_policy() -> Result<PrefillTilePolicy, String> {
    tile_policy_of(tile_word_from_env()?.as_deref(), PrefillOptions::from_env()?.tiles)
}

/// [`parse_prefill_tile_policy`] for a process with `tiles`: where a stage keeps two widths
/// resident and no width was asked for, the engine chooses it ([`two_width_rows`]).
// TODO(proof #1217): a width that was asked for is the policy; Auto without being asked
// only where two widths are resident.
fn tile_policy_of(raw: Option<&str>, tiles: crate::engine::nemochonk::cards::prefill_cache::TileOptions) -> Result<PrefillTilePolicy, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None if tiles.two_resident() => Ok(PrefillTilePolicy::Auto),
        word => parse_prefill_tile_policy(word),
    }
}

/// The expert slot height of this process's settings ([`TileOptions::parse`]), which in the wide
/// command area is the engine's choice where none was asked for.
///
/// [`TileOptions::parse`]: crate::engine::nemochonk::cards::prefill_cache::TileOptions
pub(crate) fn prefill_slot_h() -> Result<u32, String> {
    Ok(PrefillOptions::from_env()?.tiles.slot_h)
}

/// A load's tile width and what `plan` makes of it. A width the engine chose itself
/// ([`narrow_tiles_instead`]) that the load has no plan for, by its memory or its formats, gives
/// way to tiles of 1,024 rows, with a line in the log if `log`; any other width fails with its numbers.
// TODO(proof #1217): the launch and the check before it plan the same width for one load.
pub(crate) fn with_admitted_tiles<T>(
    policy: PrefillTilePolicy,
    tile_rows: u32,
    log: bool,
    plan: impl Fn(u32) -> Result<T, String>,
) -> Result<(u32, T), String> {
    let narrow = narrow_tiles_instead(policy, tile_rows, PrefillOptions::from_env()?.tiles);
    match plan(tile_rows) {
        Err(why) if narrow => {
            let made = plan(NEMOCHONK_TILE_ROWS)?;
            if log {
                eprintln!("[gaudium] prompt tiles of 1,024 rows: this load has no plan with tiles of {tile_rows} rows ({why})");
            }
            Ok((NEMOCHONK_TILE_ROWS, made))
        }
        made => Ok((tile_rows, made?)),
    }
}

/// Parses [`PREFILL_TILE_ENV`] as a fixed tile width (`1024`, `2048`, `4096`, `8192`).
/// Note: callers that also support `auto` should use [`parse_prefill_tile_policy`].
// TODO(proof #1217): returns only 1024, 2048, 4096 or 8192 (multiples of 1024 and <= V2_MAX_WIDE_MOE_ROWS).
pub fn parse_prefill_tile_rows(raw: Option<&str>) -> Result<u32, String> {
    match parse_prefill_tile_policy(raw)? {
        PrefillTilePolicy::Fixed(n) => Ok(n),
        PrefillTilePolicy::Auto => Err(format!(
            "{PREFILL_TILE_ENV}=auto requires cluster geometry; use resolve_prefill_tile_policy"
        )),
    }
}

/// Resolves [`PREFILL_TILE_ENV`] from the current environment (defaults to `1024`).
pub fn resolve_prefill_tile_rows() -> Result<u32, String> {
    parse_prefill_tile_rows(tile_word_from_env()?.as_deref())
}

/// Selects the per-prompt tile width under `GAUDIUM_NEMO_PREFILL_TILE=auto`, clamped to the
/// stage arena's admitted `max_tile_rows` and strictly capped at [`AUTO_MAX_PREFILL_TILE_ROWS`]
/// (`2,048` — `auto` never selects regressive `4,096`):
/// - Single-card (`world_size <= 1`, e.g., 1-card Nano): stays at `1,024` (live HL-225 evidence
///   showed `T=2048` gained `+11.2%` at `8K` where only 2 buckets exist, then regressed `-9.4%` at
///   `31K` once multi-bucket + `want_last_row_head` `prefill_cache` entries evicted `wide_moe_cache`,
///   and `T=4096` regressed `-46%`).
/// - Multi-card (`world_size >= 2`, e.g., 4-card Flash): `1,024` for `<= 32K` (avoids 4-stage
///   pipeline fill/drain bubble on `8K–32K`), `2,048` for `> 32K` when admitted within multi-bucket
///   zero-eviction command-page headroom.
// TODO(proof #1217): always returns 1024 on world_size <= 1 and a value in {1024, 2048}
// strictly <= min(max_tile_rows, AUTO_MAX_PREFILL_TILE_ROWS) on world_size >= 2.
pub fn adaptive_prompt_tile_rows(
    prompt_remain: usize,
    max_tile_rows: u32,
    world_size: usize,
) -> u32 {
    adaptive_prompt_tile_rows_with_pool_pin(prompt_remain, max_tile_rows, world_size, false)
}

/// Like [`adaptive_prompt_tile_rows`], with explicit `pool_pin` (`GAUDIUM_NEMO_PREFILL_POOL_PIN=1`):
/// - `pool_pin == false`: keeps single-card Nano at `1,024` and multi-card Flash at `<= 2,048`
///   (`<= 32K -> 1,024`, `> 32K -> 2,048`, never `4,096`).
/// - `pool_pin == true`: because stale `prefill_cache` buckets are proactively dropped before
///   compiling the next bucket (protecting `wide_moe_cache` and `decode_cache` with `0` evictions),
///   unlocks `2,048` (and `4,096` when admitted by single-active-bucket fit) on both 1-card Nano
///   (`< 2K -> 1,024`, `2K..4K -> 2,048`, `>= 4K -> 4,096` clamped to `max_tile_rows`) and
///   multi-card Flash (`<= 32K -> 1,024`, `32K..64K -> 2,048`, `> 64K -> 4,096` clamped to `max_tile_rows`).
// TODO(proof #1217): always returns a value in {1024, 2048, 4096, 8192} <= max_tile_rows
// (and <= AUTO_MAX_PREFILL_TILE_ROWS when !pool_pin, or 1024 on world_size <= 1 when !pool_pin).
pub fn adaptive_prompt_tile_rows_with_pool_pin(
    prompt_remain: usize,
    max_tile_rows: u32,
    world_size: usize,
    pool_pin: bool,
) -> u32 {
    if !pool_pin {
        let cap = max_tile_rows.clamp(NEMOCHONK_TILE_ROWS, AUTO_MAX_PREFILL_TILE_ROWS);
        if world_size <= 1 {
            return NEMOCHONK_TILE_ROWS;
        }
        return if prompt_remain <= 32_768 {
            NEMOCHONK_TILE_ROWS
        } else {
            AUTO_MAX_PREFILL_TILE_ROWS.min(cap)
        };
    }
    let cap = max_tile_rows.clamp(NEMOCHONK_TILE_ROWS, V2_MAX_WIDE_MOE_ROWS);
    let desired = if world_size <= 1 {
        if prompt_remain < 2_048 {
            1_024
        } else if prompt_remain < 4_096 {
            2_048
        } else if prompt_remain < 8_192 {
            4_096
        } else {
            8_192
        }
    } else if prompt_remain <= 32_768 {
        1_024
    } else if prompt_remain <= 65_536 {
        2_048
    } else if prompt_remain <= 131_072 {
        4_096
    } else {
        8_192
    };
    desired.min(cap)
}

/// Resolves the stage arena's maximum tile width (`arena.border_rows`) for `policy`.
///
/// For `PrefillTilePolicy::Fixed(t)`, returns `t` directly (pre-open HBM & page-pool validation
/// happens in [`plan_from_spec_with_formats_and_slot_h`]).
/// For `PrefillTilePolicy::Auto` without the pool pin, never selects `4,096`, keeps single-card Nano at `1,024`, and
/// on multi-card clusters picks `2,048` only when `2 * prefill_cache + ALL stage wide_moe_cache
/// + AUTO_CACHE_RESERVE_PAGES <= 32,766` across every stage (preventing bucket-transition /
/// `want_last_row_head` `wide_moe_cache` eviction thrashing).
// TODO(proof #1217): Auto returns only 1024 (world_size <= 1) or a width in {1024, 2048}
// whose 2*prefill_p + all_moe_p + AUTO_CACHE_RESERVE_PAGES <= MAX_STOCK_SHARED_BYTES / 4096.
pub fn resolve_arena_tile_rows_for_spec(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    slot_h: u32,
) -> Result<u32, String> {
    resolve_arena_tile_choice(policy, spec, world_size, max_ctx, lanes, slot_h).map(|(rows, _)| rows)
}

/// [`resolve_arena_tile_rows_for_spec`] with the reason of [`arena_tile_choice`].
pub(crate) fn resolve_arena_tile_choice(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    slot_h: u32,
) -> Result<(u32, Option<String>), String> {
    resolve_arena_tile_choice_for_route(policy, spec, world_size, max_ctx, lanes, slot_h, false)
}

pub(crate) fn resolve_arena_tile_choice_for_route(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    slot_h: u32,
    flash_single_wide: bool,
) -> Result<(u32, Option<String>), String> {
    let mut options = PrefillOptions::from_env()?;
    options.tiles.slot_h = slot_h;
    arena_tile_choice_for_route(policy, spec, world_size, max_ctx, lanes, options, flash_single_wide)
}

/// [`resolve_arena_tile_rows_for_spec`] under `options`. With the pool pin the programs of one
/// context length are resident, else those of two, and the widths above 2,048 are not considered.
// TODO(proof #1217): Auto selects a width only if on every stage the prompt programs it
// keeps, all experts and the reserve stay within the pages of the stage's session; Fixed only one its settings admit.
pub(crate) fn arena_tile_rows(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    options: PrefillOptions,
) -> Result<u32, String> {
    arena_tile_choice(policy, spec, world_size, max_ctx, lanes, options).map(|(rows, _)| rows)
}

/// What a stage in the wide command area keeps free beside the prompt programs and experts of two
/// resident tile widths: the decode programs of the start (9,799 pages for one user on one card;
/// 5,707..6,199 pages per rank on single-lane four-card Flash) and the reserve of two widths.
const TWO_WIDTH_RESERVE_PAGES: u64 = 16_384;
const FOUR_STAGE_TWO_WIDTH_RESERVE_PAGES: u64 = 12_288;

fn two_width_reserve_pages(flash_single_wide: bool) -> u64 {
    if flash_single_wide {
        FOUR_STAGE_TWO_WIDTH_RESERVE_PAGES
    } else {
        TWO_WIDTH_RESERVE_PAGES
    }
}

/// The widest tile of an automatic load in the wide command area, where tiles of 1,024 rows stay
/// resident beside it for short prompts and the rest of long ones: the widest of 4,096 and 2,048
/// rows whose prompt program and experts fit, with those of the narrow width and
/// [`two_width_reserve_pages`], the pages of every stage's session. No context length decides.
/// Wider tiles gained nothing on the card (211 ms per 1,024 rows at 8,192 against 213 to 216).
/// With no such width the load runs tiles of 1,024 rows, and the reason is returned for the log.
// TODO(proof #1217): a width above 1,024 rows is returned only if both widths and the
// reserve fit the pages of every stage; otherwise 1,024 rows with the pages that were missing.
pub(crate) fn two_width_stage_need(
    spec: &NemoChonkSpec,
    blocks: std::ops::Range<usize>,
    rows: u32,
    max_ctx: u64,
    lanes: usize,
    options: PrefillOptions,
    flash_single_wide: bool,
) -> Result<u64, String> {
    let users = lanes.max(1) as u64;
    let full = stage_pages(spec, blocks.clone(), rows, max_ctx, options)?;
    let narrow = stage_pages(spec, blocks, NEMOCHONK_TILE_ROWS, max_ctx, options)?;
    // (each user has prompt programs of its own; the experts serve them all)
    Ok(
        users * (full.prefill + narrow.prefill)
            + full.all_moe
            + narrow.all_moe
            + two_width_reserve_pages(flash_single_wide),
    )
}

fn two_width_rows(
    spec: &NemoChonkSpec,
    stages: usize,
    max_ctx: u64,
    lanes: usize,
    options: PrefillOptions,
    flash_single_wide: bool,
) -> Result<(u32, Option<String>), String> {
    let (n, pool) = (spec.blocks.len(), options.tiles.pool_pages);
    let mut missing = None;
    for rows in [MAX_WIDE_MOE_ROWS, AUTO_MAX_PREFILL_TILE_ROWS] {
        if options.tiles.check_rows(rows).is_err() {
            continue;
        }
        let mut worst = (0, 0);
        for r in 0..stages {
            let blocks = r * n / stages..(r + 1) * n / stages;
            let need = two_width_stage_need(spec, blocks, rows, max_ctx, lanes, options, flash_single_wide)?;
            worst = worst.max((need, r));
        }
        if worst.0 <= pool {
            return Ok((rows, None));
        }
        missing.get_or_insert((rows, worst));
    }
    Ok((NEMOCHONK_TILE_ROWS, missing.map(|(rows, (need, stage))| {
        format!("prompt tiles of 1,024 rows: tiles of {rows} rows beside them need {need} command pages on stage {stage}, its session has {pool}")
    })))
}

/// Whether a load whose plan with tiles of `rows` did not fit its cards is planned again with
/// tiles of 1,024 rows: an automatic load in the wide command area, where the engine chose the
/// width. A width that was asked for, and a load elsewhere, fail with their numbers as before.
// TODO(proof #1217): only a width the engine chose itself is ever replaced by a narrower one.
fn narrow_tiles_instead(policy: PrefillTilePolicy, rows: u32, tiles: crate::engine::nemochonk::cards::prefill_cache::TileOptions) -> bool {
    policy.is_auto() && rows > NEMOCHONK_TILE_ROWS && tiles.two_resident()
}

/// [`arena_tile_rows`] with the reason, for the log, why an automatic load keeps tiles of 1,024 rows.
pub(crate) fn arena_tile_choice(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    options: PrefillOptions,
) -> Result<(u32, Option<String>), String> {
    arena_tile_choice_for_route(policy, spec, world_size, max_ctx, lanes, options, false)
}

pub(crate) fn arena_tile_choice_for_route(
    policy: PrefillTilePolicy,
    spec: &NemoChonkSpec,
    world_size: usize,
    max_ctx: u64,
    lanes: usize,
    options: PrefillOptions,
    flash_single_wide: bool,
) -> Result<(u32, Option<String>), String> {
    let tiles = options.tiles;
    if !SUPPORTED_PREFILL_SLOT_H.contains(&tiles.slot_h) {
        return Err(format!("{PREFILL_SLOT_H_ENV}={} is unsupported; expected 32 or 64", tiles.slot_h));
    }
    if let PrefillTilePolicy::Fixed(rows) = policy {
        tiles.check_rows(rows)?;
        return Ok((rows, None));
    }
    let stages = world_size.max(1);
    if tiles.two_resident() {
        return two_width_rows(spec, stages, max_ctx, lanes, options, flash_single_wide);
    }
    let cap = if tiles.pool_pin { tiles.max_rows() } else { AUTO_MAX_PREFILL_TILE_ROWS };
    let (resident, reserve) = if tiles.pool_pin { (1, POOL_PIN_DECODE_RESERVE_PAGES) } else { (2, AUTO_CACHE_RESERVE_PAGES) };
    let mut rows = adaptive_prompt_tile_rows_with_pool_pin(max_ctx as usize, cap, stages, tiles.pool_pin);
    let n = spec.blocks.len();
    while rows > NEMOCHONK_TILE_ROWS {
        let mut fits = true;
        for r in 0..stages {
            // (an even cut, as the placement makes it)
            let p = stage_pages(spec, r * n / stages..(r + 1) * n / stages, rows, max_ctx, options)?;
            fits &= resident * p.prefill + p.all_moe + reserve <= tiles.pool_pages;
        }
        if fits {
            return Ok((rows, None));
        }
        rows /= 2;
    }
    Ok((NEMOCHONK_TILE_ROWS, None))
}

/// Whether a stage whose session has `pool` command pages holds the prompt program of a tile wider
/// than 1,024 rows beside the experts it keeps and the decode reserve; if not, that reserve.
// TODO(proof #1217): a tile wider than 1,024 rows is admitted only if this holds for the
// pages of the session each stage opens.
fn wide_tile_room(p: crate::engine::nemochonk::cards::prefill_cache::StagePages, tile_rows: u32, pool: u64) -> Result<(), u64> {
    // (tiles above 4,096 rows run with the pool pin, which keeps all experts resident)
    let experts = match p.one_moe {
        0 => 0,
        _ if tile_rows > MAX_WIDE_MOE_ROWS => p.all_moe,
        one => one.max(2_048),
    };
    let reserve = experts + POOL_PIN_DECODE_RESERVE_PAGES;
    if p.prefill + reserve > pool { Err(reserve) } else { Ok(()) }
}

/// Maximum context length per lane supported by NemoChonk (1,048,576 tokens).
pub const NEMOCHONK_MAX_CTX: u64 = 1_048_576;

/// Resolves the ordered PCI card list from an explicit `--cards` option, `GAUDIUM_CARDS`, or
/// `IG_PCI` (whitespace- or comma-separated).
pub fn resolve_cards_list(explicit: Option<&str>) -> Result<String, String> {
    let blank = |s: &str| s.trim().is_empty();
    crate::engine::multi_card::pci::named_cards(explicit.filter(|s| !blank(s)))
        .or_else(|| std::env::var("IG_PCI").ok().filter(|s| !blank(s)))
        .map(|list| list.split_whitespace().collect::<Vec<_>>().join(","))
        .ok_or_else(|| "NemoChonk requires --cards <pci0[,pci1,...]> (or GAUDIUM_CARDS / IG_PCI)".into())
}

/// Resolved multi-card launch plan produced before opening any card.
#[derive(Clone, Debug)]
pub struct NemoChonkLaunchPlan {
    pub cards: Vec<PciAddr>,
    pub transport: TransportKind,
    pub placement: PlacementPlan,
    pub drafter: DrafterKind,
    pub ledger: [u64; 5],
}

impl NemoChonkLaunchPlan {
    /// Summarizes the 5-category HBM ledger `[weights, kv, state, scratch, workspace]` summed
    /// across all stages of `placement`.
    pub fn ledger_of(plan: &PlacementPlan) -> [u64; 5] {
        let weights = plan.stages.iter().map(|s| s.weights_bytes).sum();
        let kv = plan.stages.iter().map(|s| s.kv_cache_bytes).sum();
        let state = plan.stages.iter().map(|s| s.state_bytes).sum();
        let scratch = plan.stages.iter().map(|s| s.scratch_bytes).sum();
        let workspace = plan
            .stages
            .iter()
            .map(|s| s.activation_bytes + s.route_bytes + s.session_reserve_bytes)
            .sum();
        [weights, kv, state, scratch, workspace]
    }
}

/// Resolves PCI cards, validates transport (keeping network firmware off by default), and runs
/// exact N-card placement from `params.json` + checkpoint index BEFORE opening any card.
pub fn plan_from_dir(
    model_dir: &Path,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    include_vision: bool,
    drafter: DrafterKind,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
) -> Result<NemoChonkLaunchPlan, String> {
    let spec = NemoChonkSpec::from_dir(model_dir).map_err(|e| e.to_string())?;
    let formats = StageFormats::from_env(&spec)?;
    let spec = spec.with_scan(&formats, true)?;
    plan_from_spec(
        &spec,
        pci_list,
        max_ctx,
        lanes,
        tile_rows,
        include_vision,
        drafter,
        transport_cfg,
        explicit_budgets,
    )
}

/// Resolves a CLI/server `--kv-cache` selection into the NemoChonk attention K/V cache format.
///
/// Both BF16 (default, `1,024 B/tok`) and FP8 group-128 (`528 B/tok`) attention K/V caches are
/// supported on live Direct-SCAL workers.
// TODO(proof #1217): only KvBf16 and KvFp8 (with kv_fp8_values == false) are admitted.
pub fn resolve_kv_format(
    kv_dtype: crate::decisions::KvDtype,
    kv_fp8_values: bool,
) -> Result<crate::engine::nemochonk::spec::KvCacheFormat, String> {
    use crate::engine::nemochonk::spec::KvCacheFormat;
    use crate::decisions::KvDtype;
    if kv_fp8_values {
        return Err(
            "NemoChonk Direct supports --kv-cache bf16 (default) or --kv-cache fp8, not mixed BF16 keys with FP8 values"
                .into(),
        );
    }
    match kv_dtype {
        KvDtype::KvBf16 => Ok(KvCacheFormat::Bf16),
        KvDtype::KvFp8 => Ok(KvCacheFormat::Fp8Group128F32Scale),
        other => Err(format!(
            "NemoChonk Direct supports --kv-cache bf16 (default) or --kv-cache fp8, not {}",
            crate::core::kv_cache::kv_dtype_name(other),
        )),
    }
}

/// Resolves an optional CLI/server `--indexer-cache` selection into the NemoChonk sparse-attention
/// indexer key cache format (`None` keeps the default FP8 group-128 format).
// TODO(proof #1217): only None, KvFp8, and KvBf16 are admitted for NemoChonk indexer keys.
pub fn resolve_indexer_format(
    indexer_kv_dtype: Option<crate::decisions::KvDtype>,
) -> Result<Option<crate::engine::nemochonk::spec::IndexerCacheFormat>, String> {
    use crate::engine::nemochonk::spec::IndexerCacheFormat;
    use crate::decisions::KvDtype;
    match indexer_kv_dtype {
        None => Ok(None),
        Some(KvDtype::KvFp8) => Ok(Some(IndexerCacheFormat::Fp8Group128)),
        Some(KvDtype::KvBf16) => Ok(Some(IndexerCacheFormat::Bf16)),
        Some(other) => Err(format!(
            "NemoChonk Direct supports --indexer-cache fp8 (default) or --indexer-cache bf16, not {}",
            crate::core::kv_cache::kv_dtype_name(other),
        )),
    }
}

/// Same as [`plan_from_dir`] from an already-parsed [`NemoChonkSpec`] (used by host tests and
/// alias admission), using the checkpoint's default attention K/V format.
#[allow(clippy::too_many_arguments)]
pub fn plan_from_spec(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    include_vision: bool,
    drafter: DrafterKind,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
) -> Result<NemoChonkLaunchPlan, String> {
    plan_from_spec_with_kv(
        spec,
        pci_list,
        max_ctx,
        lanes,
        tile_rows,
        include_vision,
        drafter,
        None,
        transport_cfg,
        explicit_budgets,
    )
}

/// Same as [`plan_from_spec`] with an optional attention K/V format override (`None` = default
/// BF16 attention K/V + FP8 indexer keys).
#[allow(clippy::too_many_arguments)]
pub fn plan_from_spec_with_kv(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    include_vision: bool,
    drafter: DrafterKind,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
) -> Result<NemoChonkLaunchPlan, String> {
    plan_from_spec_with_formats(
        spec,
        pci_list,
        max_ctx,
        lanes,
        tile_rows,
        include_vision,
        drafter,
        kv_format,
        None,
        transport_cfg,
        explicit_budgets,
    )
}

/// The weight formats of a load of `cfg` and the settings its card workers resolve them from
/// again: what `--precision` and this process's `GAUDIUM_NEMO_*` settings ask for together, or
/// the refusal of a load that would not run what it was asked. Reads the checkpoint's description
/// only; no card is opened.
// TODO(proof #1217): the server's plan, the parent's placement, every card worker and the
// model's description all have the formats this returns for the load's configuration.
pub fn admitted_formats(cfg: &Qwen3Config, spec: &NemoChonkSpec) -> Result<(StageFormats, FormatSettings), String> {
    admitted_words(cfg.precision, cfg.lm_head)?;
    if cfg.fp8_calibrate || cfg.fp8_act.is_some() || cfg.fp8_cache.is_some() || cfg.kv_calibrate || cfg.kv_scales.is_some() {
        return Err("NemoChonk Direct does not consume external FP8 calibration, scales or caches".into());
    }
    // TODO(proof #1217): no explicit drafter precision or calibration flag is silently
    // dropped on NemoChonk Direct.
    for (option, named) in [
        ("--draft-fp8", cfg.step.draft_fp8.is_some()),
        ("--draft-head", cfg.step.draft_head.is_some()),
        ("--draft-experts", cfg.parts.draft_experts.is_some()),
    ] {
        if named && cfg.spec.is_none() {
            return Err(format!("{option} names a part of a drafter, and this load has none (--draft-model <id>=mtp)"));
        }
    }
    if cfg.step.draft_fp8_act.is_some() {
        return Err("NemoChonk Direct takes no --draft-fp8-act; it does not consume external drafter activation scale tables".into());
    }
    if cfg.step.draft_fp8_calibrate.is_some() {
        return Err("NemoChonk Direct takes no --draft-fp8-calibrate; it does not calibrate external drafter activation scales".into());
    }
    StageFormats::of_named(spec, cfg.precision, FormatSettings::from_env(), &named_parts(cfg))
}

/// The parts whose format an option of this load names. A named BF16 stays apart from a part nobody named.
fn named_parts(cfg: &Qwen3Config) -> NamedParts {
    let head = cfg.lm_head.is_fp8();
    NamedParts {
        parts: cfg.parts,
        target_head_fp8: (cfg.lm_head_named || head).then_some(head),
        draft_fp8: cfg.step.draft_fp8,
        draft_head: cfg.step.draft_head,
    }
}

/// What [`admitted_formats`] refuses without the checkpoint's description, for the server to
/// refuse an alias while it reads its options.
pub fn admitted_words(precision: WeightPrecision, lm_head: crate::engine::lm_head::LmHeadPrecision) -> Result<(), String> {
    if lm_head == crate::engine::lm_head::LmHeadPrecision::Fp8Amax {
        return Err("Direct NemoChonk takes --lm-head bf16 or fp8, not fp8-amax".into());
    }
    FormatSettings::default().with_precision(precision).map(drop)
}

/// Same as [`plan_from_spec`] with optional attention K/V and sparse-indexer key format overrides
/// (`None` keeps defaults: BF16 attention K/V + FP8 group-128 indexer keys), for a load whose
/// weight formats this process's settings alone decide.
#[allow(clippy::too_many_arguments)]
pub fn plan_from_spec_with_formats(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    include_vision: bool,
    drafter: DrafterKind,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
) -> Result<NemoChonkLaunchPlan, String> {
    plan_from_spec_with_formats_and_slot_h(
        spec,
        pci_list,
        max_ctx,
        lanes,
        tile_rows,
        prefill_slot_h()?,
        include_vision,
        drafter,
        kv_format,
        indexer_format,
        transport_cfg,
        explicit_budgets,
    )
}

/// Same as [`plan_from_spec_with_formats`] with explicit V2 prefill slot height (`32` or `64`).
#[allow(clippy::too_many_arguments)]
pub fn plan_from_spec_with_formats_and_slot_h(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    prefill_slot_h: u32,
    include_vision: bool,
    drafter: DrafterKind,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
) -> Result<NemoChonkLaunchPlan, String> {
    plan_load(
        spec, pci_list, max_ctx, lanes, tile_rows, prefill_slot_h, include_vision, drafter,
        kv_format, indexer_format, transport_cfg, explicit_budgets, &StageFormats::from_env(spec)?,
    )
}

/// [`plan_from_spec_with_formats_and_slot_h`] of a load in the weight formats `formats`
/// ([`admitted_formats`]).
#[allow(clippy::too_many_arguments)]
pub fn plan_load(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    prefill_slot_h: u32,
    include_vision: bool,
    drafter: DrafterKind,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
    formats: &StageFormats,
) -> Result<NemoChonkLaunchPlan, String> {
    let patches = include_vision.then_some(0);
    let include_mtp = matches!(drafter, DrafterKind::BuiltInMtp { .. });
    plan_with_readers(
        spec, pci_list, max_ctx, lanes, tile_rows, prefill_slot_h, patches, drafter, include_mtp,
        kv_format, indexer_format, transport_cfg, explicit_budgets, None, formats,
    )
}

/// Builds per-rank [`CardBudget`] entries from live probed `(pci, dram_bytes)` pairs using the
/// minimum capacity across all multi-card ranks (`#1610`), matching
/// [`crate::engine::nemochonk::cards::direct_stage::live_worker::spawn_with_readers`] while
/// leaving caller-supplied offline `explicit_budgets` untouched.
// TODO(proof #1217): live multi-card admission and worker startup size every rank from
// `min(dram_i)`, so stage cuts and command-area fallback agree before any card opens.
pub(crate) fn live_dram_budgets(resolved: Vec<(PciAddr, u64)>) -> Vec<CardBudget> {
    let multi = resolved.len() > 1;
    let dram_min = resolved.iter().map(|&(_, dram)| dram).min().unwrap_or(0);
    resolved
        .into_iter()
        .map(|(pci, dram)| {
            CardBudget::from_dram_bytes(pci, if multi { dram_min } else { dram }, false)
        })
        .collect()
}

/// [`plan_load`] with the readers beside the model and the tower for the patches the load serves
/// (`None`: no tower, 0: the most the model takes). `include_mtp`: whether the MTP block is staged
/// on the last rank (true both when `drafter` is `BuiltInMtp` and for multi-card K=0 loads).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_with_readers(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    prefill_slot_h: u32,
    vision_patches: Option<u64>,
    drafter: DrafterKind,
    include_mtp: bool,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
    readers: Option<BlockWorkspace>,
    formats: &StageFormats,
) -> Result<NemoChonkLaunchPlan, String> {
    plan_with_readers_for_route(
        spec,
        pci_list,
        max_ctx,
        lanes,
        tile_rows,
        prefill_slot_h,
        vision_patches,
        drafter,
        include_mtp,
        kv_format,
        indexer_format,
        transport_cfg,
        explicit_budgets,
        readers,
        formats,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_with_readers_for_route(
    spec: &NemoChonkSpec,
    pci_list: &str,
    max_ctx: u64,
    lanes: usize,
    tile_rows: u32,
    prefill_slot_h: u32,
    vision_patches: Option<u64>,
    drafter: DrafterKind,
    include_mtp: bool,
    kv_format: Option<crate::engine::nemochonk::spec::KvCacheFormat>,
    indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    transport_cfg: &TransportConfig,
    explicit_budgets: Option<Vec<CardBudget>>,
    readers: Option<BlockWorkspace>,
    formats: &StageFormats,
    flash_single_wide: bool,
) -> Result<NemoChonkLaunchPlan, String> {
    let raw_join = std::env::var_os(crate::engine::nemochonk::cards::stage_loader::BF16_JOIN_ENV);
    let use_builtin_mtp = matches!(drafter, DrafterKind::BuiltInMtp { .. });
    let include_mtp = include_mtp || use_builtin_mtp;
    let drafting = include_mtp.then_some((parse_pci_list(pci_list)?.len(), lanes));
    formats.bf16_join(raw_join.as_ref().map(|v| v.to_string_lossy()).as_deref(), false, drafting)?;
    if !SUPPORTED_PREFILL_SLOT_H.contains(&prefill_slot_h) {
        return Err(format!(
            "{PREFILL_SLOT_H_ENV}={prefill_slot_h} is unsupported; expected 32 or 64"
        ));
    }
    let mut options = PrefillOptions::from_env()?;
    options.tiles.slot_h = prefill_slot_h;
    options.tiles.check_rows(tile_rows)?;
    options.tiles.check_formats(tile_rows, formats)?;
    crate::engine::nemochonk::experts::activation::for_formats(formats)?;
    if lanes == 0 {
        return Err("requested 0 lanes; NemoChonk requires at least 1 lane".into());
    }
    if max_ctx == 0 || max_ctx > spec.max_position_embeddings || max_ctx > NEMOCHONK_MAX_CTX {
        let cap = spec.max_position_embeddings.min(NEMOCHONK_MAX_CTX);
        return Err(format!(
            "requested context {max_ctx} outside model range 1..={cap}"
        ));
    }
    let cards = parse_pci_list(pci_list)?;
    let transport = transport_cfg.validate(cards.len())?;

    let lookup_max = lookup_max_from_env()?;
    let budgets = match explicit_budgets {
        Some(b) => {
            if b.len() != cards.len() {
                return Err(format!(
                    "card budget count {} != PCI address count {}",
                    b.len(),
                    cards.len()
                ));
            }
            b
        }
        None => {
            let resolved = crate::engine::direct_hbm::resolve_pci_cards_dram(&cards)?;
            live_dram_budgets(resolved.into_iter().map(|(info, dram)| (info.pci, dram)).collect())
        }
    };

    if include_mtp && spec.mtp.is_none() {
        return Err("requested built-in MTP drafter, but this checkpoint has no MTP block".into());
    }
    let max_step_rows = launch_step_rows(
        lanes,
        drafter,
        use_builtin_mtp,
        packed_for_load(formats)?,
        lookup_max,
    )?;
    let state = spec.default_state_opts(max_ctx, lanes as u64)
        .with_cache_formats(kv_format, indexer_format);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let border_buffers = crate::engine::nemochonk::cards::direct_stage::border_buffers_from_env()?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let border_buffers = 1;
    let placement = crate::engine::nemochonk::cards::placement::plan_direct_for_flash_wide(
        spec,
        SpecPlacementOpts {
            state,
            max_step_rows,
            tile_rows,
            prefix_slots: 0,
            include_vision: vision_patches.is_some(),
            include_mtp,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers,
        },
        budgets,
        readers,
        vision_patches.unwrap_or(0),
        formats,
        options.tiles,
        flash_single_wide,
    )?;
    for stage in &placement.stages {
        validate_lookup_rows(lookup_max, stage.step_rows)?;
    }
    // On large tiles (`tile_rows > 1024`), verify pre-open command-page pool fit (`STOCK_SHARED_PAGES = 32,766`)
    // so no stage can exhaust DagSession's 128 MiB command pool mid-prompt (e.g. 1-card Nano at T=4096 + 1M).
    // TODO(proof #1217): every admitted (stage, max_ctx, tile_rows, prefill_slot_h) keeps
    // its cached prefill program + active wide-MoE reserve strictly below MAX_STOCK_SHARED_BYTES / 4096.
    if tile_rows > NEMOCHONK_TILE_ROWS {
        for s in &placement.stages {
            let p = stage_pages(spec, s.block_start..s.block_end, tile_rows, max_ctx, options)?;
            let pool = options.tiles.pool_pages;
            if let Err(reserve) = wide_tile_room(p, tile_rows, pool) {
                return Err(format!(
                    "stage {} [{}] {PREFILL_TILE_ENV}={tile_rows} ({PREFILL_SLOT_H_ENV}={prefill_slot_h}) at max_ctx={max_ctx} needs ~{} prefill command pages (+ {reserve} reserve) > {pool} command-page pool; use GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1, {PREFILL_TILE_ENV}=2048, {PREFILL_TILE_ENV}=auto or max_ctx<=262144",
                    s.rank, s.pci, p.prefill,
                ));
            }
            if flash_single_wide {
                let need = two_width_stage_need(
                    spec,
                    s.block_start..s.block_end,
                    tile_rows,
                    max_ctx,
                    lanes,
                    options,
                    true,
                )?;
                if need > pool {
                    return Err(format!(
                        "stage {} [{}] co-resident {tile_rows}- and 1,024-row prompt tiles at max_ctx={max_ctx} need ~{need} command pages > {pool} command-page pool",
                        s.rank, s.pci,
                    ));
                }
            }
        }
    }
    let ledger = NemoChonkLaunchPlan::ledger_of(&placement);

    Ok(NemoChonkLaunchPlan { cards, transport, placement, drafter, ledger })
}

/// Live NemoChonk engine implementing Gaudium's shared [`GenEngine`] trait over `N >= 1` cards.
pub struct NemoChonkEngine {
    spec: ModelSpec,
    cluster: CardCluster,
    /// The private profile with the wide command area the stage workers were started on, if the
    /// load has that area. Declared after the cluster, so it goes after the workers have ended.
    wide_profile: Option<crate::engine::shared::nic_profile::Wide>,
    drafter: Box<dyn NemoDrafter>,
    scheduler_cfg: SchedulerConfig,
    prefix: PrefixTracker,
    pace: LanePace,
    ledger: [u64; 5],
    spec_info: Option<SpecInfo>,
    speculative_enabled: bool,
    vision_spec: Option<VisionSpec>,
    vision_limits: Option<ImageLimits>,
    pending_images: Vec<PreparedImage>,
    kept_images: KeptImages,
    last_vision_report: Option<VisionReport>,
    /// Every part of the weights with the format this load runs it in ([`StageFormats::parts`]).
    profile_exact: bool,
    weight_parts: Vec<(&'static str, String)>,
    teardown: Teardown,
}

pub use super::scheduler::host::PersistenceStats;

pub(crate) fn build_spec_info(
    drafter_kind: DrafterKind,
    builtin_mtp_depth: usize,
) -> Option<SpecInfo> {
    let k = drafter_kind.max_draft_k().max(builtin_mtp_depth);
    let method = if builtin_mtp_depth > 0 {
        "mtp"
    } else {
        drafter_kind.label()
    };
    (k > 0).then(|| SpecInfo {
        method,
        draft_k: vec![k as u64],
        samples: super::drafter::DIRECT_DRAFTING.samples,
        tree: None,
        drafter_matrix: None,
    })
}

impl NemoChonkEngine {
    /// Live counters for this pipeline, including writes completed since the last reply.
    pub fn persistence_stats(&self) -> Option<PersistenceStats> {
        self.prefix.host.as_ref().map(|host| host.persistence_stats()).or_else(|| {
            self.prefix.monitor.as_ref().map(|m| *m.lock().unwrap_or_else(|e| e.into_inner()))
        })
    }

    pub fn new(
        spec: ModelSpec,
        cluster: CardCluster,
        drafter: Box<dyn NemoDrafter>,
        mut scheduler_cfg: SchedulerConfig,
        ledger: [u64; 5],
    ) -> Self {
        let teardown = Arc::clone(&cluster.teardown);
        if scheduler_cfg.eos_id.is_none() {
            scheduler_cfg.eos_id = spec.eos_token_ids.first().copied();
        }
        if scheduler_cfg.vocab_size == 0 {
            scheduler_cfg.vocab_size = spec.vocab as usize;
        }
        let prefix = PrefixTracker::new(scheduler_cfg.max_lanes, scheduler_cfg.tile_rows);
        let pace = LanePace::new(scheduler_cfg.max_lanes);
        let spec_info = build_spec_info(drafter.kind(), scheduler_cfg.builtin_mtp_depth);
        let speculative_enabled = spec_info.is_some();
        Self {
            spec,
            cluster,
            wide_profile: None,
            drafter,
            scheduler_cfg,
            prefix,
            pace,
            ledger,
            spec_info,
            speculative_enabled,
            vision_spec: None,
            vision_limits: None,
            pending_images: Vec::new(),
            kept_images: KeptImages::default(),
            last_vision_report: None,
            profile_exact: false,
            weight_parts: Vec::new(),
            teardown,
        }
    }

    /// Attaches a loaded Pixtral vision specification and per-load patch/token admission limits.
    pub(crate) fn with_vision(mut self, spec: VisionSpec, limits: ImageLimits) -> Self {
        self.vision_spec = Some(spec);
        self.vision_limits = Some(limits);
        self
    }

    /// Records the weight formats this engine's cards were loaded in, for its description.
    pub fn with_formats(mut self, formats: &StageFormats) -> Self {
        self.profile_exact = !formats.fp8_mode && !formats.v2_experts
            && (crate::engine::direct_trace::mark_pages() != 0 || std::env::var("GAUDIUM_NEMO_PROFILE")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")));
        self.weight_parts = formats.parts(self.spec.vocab).to_vec();
        self
    }

    /// Attaches a loaded Pixtral vision specification with admission limits derived from `cfg`.
    pub fn with_vision_cfg(self, spec: VisionSpec, cfg: &Qwen3Config) -> Self {
        let limits = ImageLimits::new("NemoChonk", cfg, Some(&spec));
        self.with_vision(spec, limits)
    }

    pub fn cluster(&self) -> &CardCluster {
        &self.cluster
    }

    /// Builds, checks, logs and publishes the itemised [`MemReport`] for a loaded NemoChonk plan.
    pub fn report_memory_plan(plan: &PlacementPlan, live: Option<&LiveReporter>) -> MemReport {
        let (mem_report, planned_total) = crate::engine::nemochonk::hbm_plan_report_of_placement(plan);
        let _ = mem_report.matches_plan(planned_total);
        mem_report.log_plan();
        if let Some(l) = live {
            mem_report.publish_live(l);
        }
        mem_report
    }


}

/// Opens a live `1..=N`-card NemoChonk Direct-SCAL engine for the HTTP server (`Route::NemoChonk`)
/// or CLI (`--nemochonk-direct`).
///
/// Validates PCI addresses, lanes (`>= 1`, bounded by per-card HBM), context (`1..=1,048,576`), transport, drafter
/// support, and per-card HBM budgets BEFORE spawning any worker process or opening any card.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn open_live(
    cfg: &Qwen3Config,
    h6: &Path,
    grant: Option<(&str, &Path)>,
) -> Result<Box<dyn GenEngine>, String> {
    open_live_with_nic(cfg, h6, grant, None)
}

const BATCHED_DRAFT_ENV: &str = "GAUDIUM_NEMO_BATCHED_DRAFT";

const PREFIX_CHECKPOINTS_ENV: &str = "GAUDIUM_NEMO_PREFIX_CHECKPOINTS";
const FAIR_PREFILL_ENV: &str = "GAUDIUM_NEMO_PREFILL_CHUNK_FAIR";
const INTERLEAVE_ENV: &str = "GAUDIUM_NEMO_PREFILL_INTERLEAVE";
const WAVE_PACK_ENV: &str = "GAUDIUM_NEMO_WAVE_PACK";

const LOOKUP_MAX_ENV: &str = "GAUDIUM_NEMO_LOOKUP_MAX";

fn parse_lookup_max(value: Option<&std::ffi::OsStr>, direct_enabled: bool) -> Result<usize, String> {
    let Some(value) = value else { return Ok(if direct_enabled { 4 } else { 0 }) };
    let width = value.to_str()
        .filter(|s| s.as_bytes().iter().all(u8::is_ascii_digit) && (s.len() == 1 || !s.starts_with('0')))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n <= 15);
    width.ok_or_else(|| format!("{LOOKUP_MAX_ENV} must be 0..=15, got {value:?}"))
}

pub(crate) fn lookup_max_from_env() -> Result<usize, String> {
    // The shared helper also supplies a minimum when its switch is absent.
    let direct = std::env::var_os("GAUDIUM_DIRECT_PROMPT_LOOKUP").is_some()
        && crate::engine::shared::spec::lookup::prompt_lookup_min().is_some();
    parse_lookup_max(std::env::var_os(LOOKUP_MAX_ENV).as_deref(), direct)
}

// TODO(proof #1217): the anchor and all lookup candidates fit every admitted verify buffer.
pub(crate) fn validate_lookup_rows(width: usize, rows: u32) -> Result<(), String> {
    if width > 15 || width >= rows as usize {
        return Err(format!("{LOOKUP_MAX_ENV}={width} plus the anchor must fit {rows} verify rows (maximum 15 drafts)"));
    }
    Ok(())
}

#[test]
fn lookup_max_is_strict_and_includes_the_anchor() {
    use std::os::unix::ffi::OsStrExt;
    assert_eq!(parse_lookup_max(None, false).unwrap(), 0);
    assert_eq!(parse_lookup_max(None, true).unwrap(), 4);
    for n in 0..=15 {
        let raw = n.to_string();
        assert_eq!(parse_lookup_max(Some(raw.as_ref()), true).unwrap(), n);
        assert!(validate_lookup_rows(n, n as u32 + 1).is_ok());
        assert!(validate_lookup_rows(n, n as u32).is_err());
        for lanes in [1, 2, 4, 8, 16, 20, 32, 65] {
            for packed in [false, true] {
                let rows = step_rows(lanes, 8, packed, n);
                assert!(validate_lookup_rows(n, rows).is_ok());
                assert!(rows <= PACKED_MAX_ROWS);
            }
        }
    }
    for bad in ["", " 1", "1 ", "1\n", "+1", "-0", "00", "01", "16", "999999999999999999999"] {
        assert!(parse_lookup_max(Some(bad.as_ref()), false).is_err());
    }
    assert!(parse_lookup_max(Some(std::ffi::OsStr::from_bytes(&[0xff])), true).is_err());
    assert!(validate_lookup_rows(usize::MAX, 16).is_err());
}

pub(crate) fn interleave_from_env() -> Result<bool, String> {
    scheduler_switch(INTERLEAVE_ENV, std::env::var_os(INTERLEAVE_ENV).as_deref())
}

fn parse_wave_pack(value: Option<&std::ffi::OsStr>, stages: usize) -> Result<bool, String> {
    match value {
        None => Ok(stages > 1),
        raw => scheduler_switch(WAVE_PACK_ENV, raw),
    }
}

pub(crate) fn wave_pack_from_env() -> Result<bool, String> {
    parse_wave_pack(std::env::var_os(WAVE_PACK_ENV).as_deref(), 1)
}

fn wave_pack_for_stages(stages: usize) -> Result<bool, String> {
    parse_wave_pack(std::env::var_os(WAVE_PACK_ENV).as_deref(), stages)
}

/// Whether the load of `cfg` is one the wide prompt tiles were measured with
/// ([`StageFormats::wide_tiles_measured`]): the launch and the server's check before it ask here.
pub(crate) fn wide_tiles_measured(
    cfg: &Qwen3Config, formats: &StageFormats, kv: crate::engine::nemochonk::spec::KvCacheFormat,
) -> Result<bool, String> {
    use crate::engine::nemochonk::cards::stage_loader::MeasuredLoad;
    let load = MeasuredLoad { max_ctx: cfg.max_ctx, checkpoints: saves_prompt_boundaries(cfg)? };
    Ok(formats.wide_tiles_measured(kv == crate::engine::nemochonk::spec::KvCacheFormat::Bf16, load))
}

fn saves_prompt_boundaries(cfg: &Qwen3Config) -> Result<bool, String> {
    let boundaries = scheduler_switch(PREFIX_CHECKPOINTS_ENV, std::env::var_os(PREFIX_CHECKPOINTS_ENV).as_deref())?;
    Ok(boundaries || cfg.prompt_store.is_some())
}

// TODO(proof #1217): only draft batching defaults on and only literal 0 or 1 can override it.
fn scheduler_switch(name: &str, value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value {
        None => Ok(name == BATCHED_DRAFT_ENV),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" => Ok(true),
        Some(v) => Err(format!("{name} must be 0 or 1, got {v:?}")),
    }
}

/// Whether this load's writing steps of several users share one program. Resolved from the load's own
/// formats, the same way in placement, scheduler and worker. The shared program reads its weights as
/// they are, so it cannot run the lossless ones. With an FP8 target head it runs when asked for.
// TODO(proof #1217): no packed step reads a compressed weight, and an explicit wish is kept
// or refused before a card is opened.
fn packed_step(raw: Option<&str>, formats: &StageFormats) -> Result<bool, String> {
    let reads_plain = !formats.lbf16_trunk && !formats.lbf16_head;
    match raw {
        None => Ok(reads_plain && formats.target_head == DensePrecision::Bf16),
        Some(_) if !parse_packed_step_env(raw) => Ok(false),
        Some(_) if !reads_plain => Err(format!(
            "{PACKED_STEP_ENV}=1 does not run lossless target weights; leave it unset or serve them without GAUDIUM_NEMO_LBF16_TRUNK and GAUDIUM_NEMO_LBF16_HEAD"
        )),
        Some(_) => Ok(true),
    }
}

pub(crate) fn packed_for_load(formats: &StageFormats) -> Result<bool, String> {
    let raw = std::env::var_os(PACKED_STEP_ENV);
    packed_step(raw.as_ref().map(|v| v.to_string_lossy()).as_deref(), formats)
}

#[test]
fn packed_steps_follow_the_formats_of_the_load() {
    let fp8_head = StageFormats { target_head: DensePrecision::Fp8, ..StageFormats::BF16 };
    let fp8_experts = StageFormats { v2_experts: true, ..StageFormats::BF16 };
    let trunk = StageFormats { lbf16_trunk: true, ..StageFormats::BF16 };
    let head = StageFormats { lbf16_head: true, ..StageFormats::BF16 };
    for (formats, usual, asked) in [
        (StageFormats::BF16, true, Some(true)),
        (fp8_experts, true, Some(true)),
        (fp8_head, false, Some(true)),
        (trunk, false, None),
        (head, false, None),
    ] {
        assert_eq!(packed_step(None, &formats), Ok(usual));
        assert_eq!(packed_step(Some("1"), &formats).ok(), asked);
        for off in ["0", "false", ""] {
            assert_eq!(packed_step(Some(off), &formats), Ok(false));
        }
    }
}

// TODO(proof #1217): both placement and launch reserve every row of an enabled group.
fn step_rows(lanes: usize, single: u32, packed: bool, lookup_max: usize) -> u32 {
    let single = single.max(1 + lookup_max as u32);
    if lanes > 1 && packed { single.max(PACKED_STEP_DEFAULT_ROWS) } else { single }
}

/// Verify rows reserved for a load across pre-open placement, server routing, and live worker
/// launch: built-in MTP reserves 8 verify rows even when `GAUDIUM_NEMO_LOOKUP_MAX=0`, while other
/// loads reserve `max(4, drafter.max_draft_k() + 1)` before prompt-lookup and packed-step floors.
// TODO(proof #1217): pre-open placement, server routing, and live worker launch compute
// `max_step_rows` through this single rule.
pub(crate) fn launch_step_rows(
    lanes: usize,
    drafter: DrafterKind,
    use_builtin_mtp: bool,
    packed: bool,
    lookup_max: usize,
) -> Result<u32, String> {
    let single = if use_builtin_mtp {
        8
    } else {
        u32::try_from(drafter.max_draft_k())
            .ok()
            .and_then(|k| k.checked_add(1))
            .ok_or("NemoChonk draft width overflow")?
            .max(4)
    };
    Ok(step_rows(lanes, single, packed, lookup_max))
}

#[test]
fn batch_switches_and_row_reservations() {
    for name in [BATCHED_DRAFT_ENV, FAIR_PREFILL_ENV, INTERLEAVE_ENV, PREFIX_CHECKPOINTS_ENV, WAVE_PACK_ENV] {
        assert_eq!(scheduler_switch(name, None).unwrap(), name == BATCHED_DRAFT_ENV);
        assert!(!scheduler_switch(name, Some("0".as_ref())).unwrap());
        assert!(scheduler_switch(name, Some("1".as_ref())).unwrap());
        for v in ["", "2", "yes", "true", " 1", "0 ", "+1", "-0", "01", "1\n", "on", "false"] {
            assert!(scheduler_switch(name, Some(v.as_ref())).unwrap_err().contains(name));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bad = std::ffi::OsStr::from_bytes(&[0xff]);
        assert!(scheduler_switch(WAVE_PACK_ENV, Some(bad)).unwrap_err().contains(WAVE_PACK_ENV));
    }
    assert!(!parse_wave_pack(None, 1).unwrap());
    assert!(parse_wave_pack(None, 2).unwrap());
    assert!(parse_wave_pack(None, 4).unwrap());
    assert!(!parse_wave_pack(Some("0".as_ref()), 4).unwrap());
    assert!(parse_wave_pack(Some("1".as_ref()), 1).unwrap());
    assert!(parse_wave_pack(Some("yes".as_ref()), 4).unwrap_err().contains(WAVE_PACK_ENV));
    for lanes in 1..=16 {
        assert_eq!(step_rows(lanes, 4, false, 0), 4);
        assert_eq!(step_rows(lanes, 8, true, 0), if lanes == 1 { 8 } else { 16 });
    }
}

/// What a load of `cfg` is before anything is placed: its cards, its drafter, the checkpoint's
/// description and the formats of its weights and caches. Read from the configuration and the
/// checkpoint alone.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct Admission {
    pub(crate) pci_list: String,
    pub(crate) cards: Vec<PciAddr>,
    pub(crate) use_builtin_mtp: bool,
    /// Whether the MTP block is staged: for a load that drafts with it, and on several cards always.
    pub(crate) include_mtp: bool,
    pub(crate) nc_spec: NemoChonkSpec,
    pub(crate) formats: StageFormats,
    pub(crate) settings: FormatSettings,
    pub(crate) kv_format: crate::engine::nemochonk::spec::KvCacheFormat,
    pub(crate) indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
}

/// Admits a load of `cfg` or refuses it with the reason: the first step of [`place_load`], and the
/// check of a start that has not asked a card for its memory yet.
// TODO(proof #1217): a load refused here is refused by its launch, for the same reason.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn admit_load(cfg: &Qwen3Config) -> Result<Admission, String> {
    let pci_list = resolve_cards_list(cfg.cards.as_deref())?;
    let cards = parse_pci_list(&pci_list)?;
    let use_builtin_mtp = match cfg.spec.as_ref().map(|s| &s.method) {
        None => false,
        Some(crate::engine::shared::spec::SpecMethod::Mtp { .. }) => true,
        Some(_) => {
            return Err(
                "NemoChonk Direct takes --draft-model <id>=mtp or <id>=off"
                    .into(),
            );
        }
    };
    let nc_spec = NemoChonkSpec::from_dir(&cfg.model_dir).map_err(|e| e.to_string())?;
    // (the load's weight formats, or its refusal, before a card is opened)
    let (formats, settings) = admitted_formats(cfg, &nc_spec)?;
    let nc_spec = nc_spec.with_scan(&formats, true)?;
    let kv_format = resolve_kv_format(cfg.kv_dtype, cfg.kv_fp8_values == Some(true))?;
    let indexer_format = resolve_indexer_format(cfg.indexer_kv_dtype)?;
    if use_builtin_mtp && nc_spec.mtp.is_none() {
        return Err("requested --draft-model <id>=mtp, but this NemoChonk checkpoint has no MTP block".into());
    }
    // Match `serve_live_card_worker`'s MTP staging decision so parent and child placements match
    // byte-for-byte on both 1-card Nano and 4-card Flash.
    let include_mtp = use_builtin_mtp || (cards.len() > 1 && nc_spec.mtp.is_some());
    Ok(Admission { pci_list, cards, use_builtin_mtp, include_mtp, nc_spec, formats, settings, kv_format, indexer_format })
}

/// The name of a standalone load of `cfg` in what is noted about its options.
pub(crate) fn model_label(cfg: &Qwen3Config) -> &str {
    cfg.model_dir.file_name().and_then(|s| s.to_str()).unwrap_or("nemochonk")
}

/// A load of `cfg` as it is admitted and placed before a card is opened: its cards, weight formats and
/// their settings, the MTP block it stages, its readers, its command area, its prompt tiles and the
/// placement on each card. The launch ([`open_live_for_alias`]) and the memory plan of a start that has
/// not opened a card yet take all of it from [`place_load`], so neither decides any of it again.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct Placed {
    pub(crate) pci_list: String,
    pub(crate) cards: usize,
    pub(crate) use_builtin_mtp: bool,
    /// Whether the MTP block is staged: for a load that drafts with it, and on several cards always.
    pub(crate) include_mtp: bool,
    pub(crate) nc_spec: NemoChonkSpec,
    pub(crate) kv_format: crate::engine::nemochonk::spec::KvCacheFormat,
    pub(crate) indexer_format: Option<crate::engine::nemochonk::spec::IndexerCacheFormat>,
    pub(crate) loaded_vision: Option<(VisionSpec, ImageLimits)>,
    pub(crate) ask: crate::engine::insight::direct::link::Ask,
    pub(crate) readers: Option<BlockWorkspace>,
    pub(crate) tap_cfg: Option<super::tap_capture::TapCaptureConfig>,
    /// The command area this was planned in. It holds for the thread while this is kept.
    pub(crate) area: Option<crate::engine::direct_owner::CommandArea>,
    pub(crate) wide_copy: Option<crate::engine::shared::nic_profile::Wide>,
    pub(crate) preserve_sram_b: bool,
    pub(crate) flash_single_wide: bool,
    pub(crate) tile_policy: PrefillTilePolicy,
    pub(crate) narrow_why: Option<String>,
    pub(crate) tile_rows: u32,
    pub(crate) max_step_rows: u32,
    pub(crate) nic_policy: crate::engine::multi_card::nic_policy::NicPolicyDecision,
    pub(crate) plan: NemoChonkLaunchPlan,
    pub(crate) formats: StageFormats,
    pub(crate) settings: FormatSettings,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Placed {
    /// The HBM the load reserves on each card stage, in rank order.
    pub(crate) fn per_card_bytes(&self) -> Vec<u64> {
        self.plan.placement.stages.iter().map(|s| s.total_hbm_bytes).collect()
    }

    /// The HBM a load may plan on each of those cards.
    pub(crate) fn per_card_usable(&self) -> Vec<u64> {
        self.plan.placement.stages.iter().map(|s| s.usable_hbm_bytes).collect()
    }

    /// The HBM the load reserves on the card that holds the most of it.
    pub(crate) fn card_bytes(&self) -> u64 {
        self.plan.placement.stages.iter().map(|s| s.total_hbm_bytes).max().unwrap_or(0)
    }
}

/// Admits and places a load of `cfg` without opening a card. `launch`: the load follows, so a copy of the
/// profile with more room for commands is made where one is chosen, and what gives way is logged; without
/// it this is the plan of a start that only asks. `budgets`: the memory of each card, where the cards are
/// not asked for it themselves.
// TODO(proof #1217): the placement a start is told before it opens a card is the one its launch makes.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn place_load(
    cfg: &Qwen3Config,
    direct_nic: Option<&Path>,
    model_label: &str,
    launch: bool,
    budgets: Option<Vec<CardBudget>>,
) -> Result<Placed, String> {
    let Admission { pci_list, cards, use_builtin_mtp, include_mtp, nc_spec, formats, settings, kv_format, indexer_format } = admit_load(cfg)?;
    let nic_policy = crate::engine::multi_card::nic_policy::check_and_note_process_nic_policy(
        cards.len(),
        cfg.nemochonk_transport.kind,
        model_label,
        direct_nic.is_some(),
    )?;
    let lanes = cfg.lanes as usize;
    let plan_drafter = if use_builtin_mtp {
        DrafterKind::BuiltInMtp {
            depth: super::drafter::DEFAULT_MTP_DEPTH,
        }
    } else {
        DrafterKind::None
    };
    let vision_max_patches = cfg.vision_max_patches;
    if vision_max_patches > 0 && cfg.vision_device == crate::decisions::VisDevice::VisHost {
        return Err("NemoChonk Direct encodes images on the card only".into());
    }
    let loaded_vision = if vision_max_patches > 0 {
        let tekken = if cfg.model_dir.join(crate::tokenizer::tekken::TEKKEN_FILE).is_file() {
            Some(crate::tokenizer::tekken::TekkenMeta::from_dir(&cfg.model_dir).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let vs = crate::engine::nemochonk::vision::vision_spec(&nc_spec, tekken.as_ref())?;
        let limits = ImageLimits::new("NemoChonk", cfg, Some(&vs));
        Some((vs, limits))
    } else {
        None
    };

    use crate::engine::nemochonk::cards::direct_stage::insight;
    if nic_policy.nic_cores_available_for_tools && cfg.steer_file.is_some() {
        return Err("NemoChonk Direct does not run steering".into());
    }
    let (ask, readers) = insight::select(
        &nc_spec, cfg.max_ctx, lanes, nic_policy.nic_cores_available_for_tools, cfg.probes_file.as_deref(), direct_nic,
    )?;
    let tap_cfg = insight::capture(&nc_spec, kv_format)?;
    let flash_single_eligible = commands::flash_single_wide_eligible(
        cfg,
        &nc_spec,
        cards.len(),
        readers.is_some(),
        use_builtin_mtp,
        kv_format,
        indexer_format,
        &formats,
    )?;
    // The tiles and the plan of the load in the command area this thread plans with: the settings
    // of the tiles follow that area, so they are read again for each area that is tried.
    let plan_load = || -> Result<_, String> {
        let tile_policy = resolve_prefill_tile_policy()?;
        let slot_h = prefill_slot_h()?;
        let active_flash_wide =
            flash_single_eligible && PrefillOptions::from_env()?.tiles.two_resident();
        let (tile_rows, narrow_why) = resolve_arena_tile_choice_for_route(
            tile_policy,
            &nc_spec,
            cards.len(),
            cfg.max_ctx,
            lanes,
            slot_h,
            active_flash_wide,
        )?;
        let placed = with_admitted_tiles(tile_policy, tile_rows, launch, |rows| {
            plan_with_readers_for_route(
                &nc_spec,
                &pci_list,
                cfg.max_ctx,
                lanes,
                rows,
                slot_h,
                (vision_max_patches > 0).then_some(vision_max_patches),
                plan_drafter,
                include_mtp,
                Some(kv_format),
                indexer_format,
                &cfg.nemochonk_transport,
                budgets.clone(),
                readers,
                &formats,
                active_flash_wide,
            )
        })?;
        Ok((tile_policy, narrow_why, active_flash_wide, placed))
    };
    let Commands {
        area,
        copy: wide_copy,
        preserve_sram_b,
        plan: (tile_policy, narrow_why, flash_single_wide, (tile_rows, plan)),
    } = plan_commands(
        cfg,
        &nc_spec,
        cards.len(),
        readers.is_some(),
        use_builtin_mtp,
        kv_format,
        indexer_format,
        &formats,
        launch,
        plan_load,
    )?;
    let max_step_rows = plan.placement.stages.first().map_or(4, |s| s.step_rows);
    let cards = cards.len();
    Ok(Placed {
        pci_list, cards, use_builtin_mtp, include_mtp, nc_spec, kv_format, indexer_format, loaded_vision, ask, readers, tap_cfg,
        area, wide_copy, preserve_sram_b, flash_single_wide, tile_policy, narrow_why, tile_rows, max_step_rows, nic_policy, plan, formats, settings,
    })
}

/// Like [`open_live`], checking the requested profile against the routed worker image.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn open_live_with_nic(
    cfg: &Qwen3Config,
    h6: &Path,
    grant: Option<(&str, &Path)>,
    direct_nic: Option<&Path>,
) -> Result<Box<dyn GenEngine>, String> {
    open_live_for_alias(cfg, h6, grant, direct_nic, model_label(cfg))
}

/// Use the same per-model NIC options as admission, even for aliases of one checkpoint.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn open_live_for_alias(
    cfg: &Qwen3Config,
    h6: &Path,
    grant: Option<(&str, &Path)>,
    direct_nic: Option<&Path>,
    model_label: &str,
) -> Result<Box<dyn GenEngine>, String> {
    // TODO(proof #1217): a single-card queue lease never reaches a multi-card NemoChonk launch.
    if grant.is_some() && parse_pci_list(&resolve_cards_list(cfg.cards.as_deref())?)?.len() > 1 {
        return Err("a model on several cards (--cards, GAUDIUM_CARDS or IG_PCI) cannot wait in the card queue, which grants one card".into());
    }
    let prefill_buckets = prefill_buckets_from_env()?;
    // Before any card opens: the cards read the same variables and refuse the same values.
    let _ = LaneSpread::from_env_for_stages(1)?;
    let lane_spread_explicit = std::env::var_os(LANE_SPREAD_ENV).is_some();
    let _ = crate::engine::nemochonk::cards::direct_stage::prepare_ahead_for_stages(1)?;
    let switch = |name: &str| scheduler_switch(name, std::env::var_os(name).as_deref());
    let draft_batching = switch(BATCHED_DRAFT_ENV)?;
    let prefix_checkpoints = switch(PREFIX_CHECKPOINTS_ENV)?;
    let fair_prefill = switch(FAIR_PREFILL_ENV)?;
    let interleave = interleave_from_env()?;
    let _ = wave_pack_from_env()?;
    let lookup_max = lookup_max_from_env()?;
    let Placed {
        pci_list, cards, use_builtin_mtp, include_mtp, nc_spec, kv_format, indexer_format, loaded_vision, ask, readers, tap_cfg,
        area: _area, wide_copy, preserve_sram_b, flash_single_wide, tile_policy, narrow_why, tile_rows, max_step_rows, nic_policy: _, plan: precheck, formats, settings,
    } = place_load(cfg, direct_nic, model_label, true, None)?;
    let lane_spread = LaneSpread::from_env_for_stages(cards)?;
    let prepare_ahead = crate::engine::nemochonk::cards::direct_stage::prepare_ahead_for_stages(cards)?;
    let wave_pack = wave_pack_for_stages(cards)?;
    let lanes = cfg.lanes as usize;
    let vision_max_patches = cfg.vision_max_patches;
    let capture = tap_cfg.is_some();
    let observe = readers.is_some() || capture;
    use crate::engine::direct_owner::{CommandArea, NEMO_WIDE};
    let packed = packed_for_load(&formats)?;
    if wide_copy.is_some() {
        eprintln!(
            "[gaudium] wide command area: {} MiB more for commands on each card, chosen for this load ({NEMO_WIDE}=0 keeps the common one)",
            CommandArea::WIDE >> 20
        );
    }
    if let Some(why) = &narrow_why {
        eprintln!("[gaudium] {why}");
    }
    // (read while the choice of the command area above still holds)
    let prefill = PrefillOptions::for_load(cards, lanes, tile_rows, &formats)?;
    if ((2..=4).contains(&lanes) && cards == 1) || (lanes > 1 && cards > 1) || (lanes == 1 && cards == 4) {
        let tiles = prefill.tiles;
        let lane_word = if lanes == 1 {
            "1 lane".to_owned()
        } else {
            format!("{lanes} lanes")
        };
        let reason = if flash_single_wide && tile_rows > NEMOCHONK_TILE_ROWS {
            "co-resident 4,096- and 1,024-row prompt tiles"
        } else if wide_copy.is_some() && lanes == 1 {
            "keep the prompt programs"
        } else if wide_copy.is_some() {
            "keep the prompt programs of all lanes"
        } else if tiles.wide_commands() > 0 {
            "inherited profile"
        } else {
            commands::common_reason(cfg, cards)
        };
        eprintln!("[nemochonk] {lane_word}, {} MiB command area ({reason}), tile={tile_rows} split={:?} slot_h={} pool_pin={}, {}",
            128 + (tiles.wide_commands() >> 20), tiles.split, tiles.slot_h, tiles.pool_pin, formats.describe(nc_spec.vocab_size));
    }
    let (report, total) = crate::engine::nemochonk::report_with_readers(&precheck.placement, readers.map_or(0, |w| w.bytes));
    let _ = report.matches_plan(total);
    report.log_plan();

    // Match the manifest selected by NemoChonkSpec::from_dir. Skip all fingerprint
    // work when the server has disabled the shared tier.
    if let Some(config) = &cfg.prompt_store {
        crate::prompt_store::Store::check_dir(config)?;
    }
    let reuse = cfg.prefix_slots > 0 || cfg.prompt_store.is_some();
    let host = if reuse && (cfg.host_cache.is_some() || cfg.prompt_store.is_some()) {
        let mut hash = crate::sha256::Sha256::new();
        let index = if cfg.model_dir.join("consolidated.safetensors.index.json").is_file() {
            "consolidated.safetensors.index.json"
        } else {
            "model.safetensors.index.json"
        };
        crate::checkpoint_id::hash_checkpoint_files(&mut hash, &cfg.model_dir, "params.json", index)
            .map_err(|e| format!("NemoChonk checkpoint identity: {e}"))?;
        hash.update_str(&crate::prompt_store::kernels_id(&cfg.kernels_dir)?);
        hash.update_str(&crate::prompt_store::switches(&["GAUDIUM_NEMO_", "GAUDIUM_DRAFT_", "GAUDIUM_DIRECT_"]));
        // The implicit expert format depends on the layout and firmware, even under the same precision word.
        hash.update_str(&format!("{formats:?}/{kv_format:?}/{indexer_format:?}/{include_mtp}"));
        Some(hash.finalize_hex())
    } else { None };

    let h6_bytes = crate::engine::direct_load::load_h6(h6).map_err(|e| e.to_string())?;

    let (cluster, placement) =
        crate::engine::nemochonk::cards::direct_stage::spawn_with_readers(
            &crate::engine::nemochonk::cards::direct_stage::LiveClusterLaunch {
                model_dir: cfg.model_dir.clone(),
                kernels_dir: cfg.kernels_dir.clone(),
                h6_bytes,
                raw_pcis: pci_list,
                max_ctx: cfg.max_ctx,
                lanes,
                max_step_rows,
                tile_rows,
                include_mtp,
                verify_transport: cfg.nemochonk_transport.verify_integrity,
                transport_kind: cfg.nemochonk_transport.kind,
                allow_network_firmware: cfg.nemochonk_transport.allow_network_firmware,
                tap_cfg,
                live_tag_prefix: crate::live_report::job_tag("nemochonk"),
                kv_format: Some(kv_format),
                indexer_format,
                vision_max_patches,
                settings,
                wide_profile: wide_copy.as_ref().map(|copy| copy.root().to_path_buf()),
                preserve_sram_b,
                flash_single_wide,
            },
            &nc_spec,
            Some(&ask),
            readers,
            grant,
        )?;

    let ledger = NemoChonkLaunchPlan::ledger_of(&placement);

    let mut model_spec = ModelSpec::from_nemochonk_spec(nc_spec);
    (model_spec.fp8_weights, model_spec.fp8_moe_experts) = formats.spec_flags();
    model_spec.kv_dtype = match kv_format {
        crate::engine::nemochonk::spec::KvCacheFormat::Bf16 => crate::decisions::KvDtype::KvBf16,
        crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
        | crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128Ue8m0 => {
            crate::decisions::KvDtype::KvFp8
        }
    };
    if let Some(idx) = indexer_format {
        model_spec.indexer_kv_dtype = Some(match idx {
            crate::engine::nemochonk::spec::IndexerCacheFormat::Bf16 => {
                crate::decisions::KvDtype::KvBf16
            }
            crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128 => {
                crate::decisions::KvDtype::KvFp8
            }
        });
    }
    let mut sched = SchedulerConfig::for_cluster(
        lanes,
        cfg.max_ctx,
        tile_rows,
        cluster.world_size(),
    )
    .with_adaptive_tile(tile_policy.is_auto())
    .with_tiles(prefill.tiles);
    if use_builtin_mtp {
        sched = sched.with_builtin_mtp(super::drafter::DEFAULT_MTP_DEPTH, lookup_max);
    }
    sched.committed_observations = observe;
    sched.capture = capture;
    sched.reader_rank = readers.map(|w| {
        let unit = w.block;
        placement.stages.iter().position(|s| (s.block_start..s.block_end).contains(&unit))
            .ok_or("reader layer missing from placement")
    }).transpose()?;
    sched.eos_id = model_spec.eos_token_ids.first().copied();
    sched.vocab_size = model_spec.vocab as usize;
    sched.enable_prefix_reuse = reuse;
    sched.prefill_buckets = prefill_buckets;
    sched.spread_lanes = lane_spread.is_on();
    sched.packed_step = packed;
    sched.wave_pack = wave_pack;
    sched.prefill_interleave = interleave;
    if interleave && lanes > 1 {
        eprintln!("NemoChonk: {INTERLEAVE_ENV}=1, rotating prompt tiles between decode waves");
    }
    sched.batched_draft = lanes > 1 && use_builtin_mtp && draft_batching;
    if lanes > 1 {
        eprintln!(
            "NemoChonk: packed_step={packed}, wave_pack={wave_pack}, batched_draft={}, fair_prefill={fair_prefill}, spread_lanes={}, prepare_ahead={prepare_ahead}",
            sched.batched_draft,
            lane_spread.is_on(),
        );
    }
    sched.prefix_checkpoints = prefix_checkpoints;
    sched.fair_prefill = fair_prefill;
    if lane_spread.is_on() && (lanes > 1 || lane_spread_explicit) {
        eprintln!(
            "NemoChonk: {LANE_SPREAD_ENV}=1, drafts run past a step that waits for the card before, drafted steps of different users enter one last-card cycle apart"
        );
    }
    sched.mask_tail = prefill.mask_tail;

    let mut engine = NemoChonkEngine::new(
        model_spec,
        cluster,
        Box::new(NullDrafter),
        sched,
        ledger,
    )
    .with_formats(&formats);
    engine.wide_profile = wide_copy;
    if let Some(checkpoint) = host {
        // (the formats this load resolved, which the command line may have chosen)
        engine.prefix.host = Some(super::scheduler::host::Host::new(
            cfg.host_cache.clone(), cfg.prompt_store.as_ref(), &checkpoint, formats, &engine.cluster,
        ));
    } else {
        let counters = Arc::new(Mutex::new(PersistenceStats {
            prewarm_compiled_entries: engine.cluster.members.iter().map(|m| m.prewarm_compiled_entries).sum(),
            ..Default::default()
        }));
        super::scheduler::host::Monitor::register(&engine.cluster.teardown, &counters);
        engine.prefix.monitor = Some(counters);
    }
    if let Some((vs, limits)) = loaded_vision {
        engine = engine.with_vision(vs, limits);
    }
    Ok(Box::new(engine))
}

/// What the live record calls this engine's requests.
const METHOD: &str = "NemoChonk Direct";

impl GenEngine for NemoChonkEngine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn max_ctx(&self) -> u64 {
        self.scheduler_cfg.max_ctx
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    fn weight_parts(&self) -> Vec<(&'static str, String)> {
        self.weight_parts.clone()
    }

    fn lanes(&self) -> usize {
        self.scheduler_cfg.max_lanes
    }

    fn spec_info(&self) -> Option<SpecInfo> {
        self.speculative_enabled
            .then(|| self.spec_info.clone())
            .flatten()
    }

    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        if on
            && self.drafter.kind() == DrafterKind::None
            && self.scheduler_cfg.builtin_mtp_depth == 0
        {
            return Err("NemoChonk engine was loaded without a drafter".into());
        }
        self.speculative_enabled = on;
        Ok(())
    }

    fn host_tier_facts(&self) -> Option<crate::engine::shared::tier_report::TierFacts> {
        self.prefix.host.as_ref().map(|h| h.facts)
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        let mut stats = self.prefix.stats().clone();
        stats.files = self.prefix.host.as_ref().and_then(|h| h.file_stats());
        Some(stats)
    }

    fn is_poisoned(&self) -> bool {
        !self.cluster.is_healthy()
    }

    fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
        Some(Arc::clone(&self.teardown))
    }

    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision_spec.as_ref()
    }

    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
        self.pending_images.clear();
        if images.is_empty() {
            return Ok(());
        }
        let Some(limits) = self.vision_limits else {
            return Err("NemoChonk Direct load has no image input enabled (--vision-max-patches)".into());
        };
        limits.validate(self.vision_spec.as_ref(), &images)?;
        self.pending_images = images;
        Ok(())
    }

    fn last_vision_report(&self) -> Option<VisionReport> {
        self.last_vision_report.clone()
    }

    fn release_vision_embeddings(&mut self) {
        self.pending_images.clear();
    }

    fn vision_shares_decode_rope(&self) -> bool {
        false
    }

    fn lanes_keep_media(&self) -> bool {
        true
    }

    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        let cancel_arc = Arc::new(AtomicBool::new(
            cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
        ));
        // A reader of the launches writes them between the tokens, so it gets each token at once.
        let live = Arc::clone(&self.cluster.live);
        let at_once = live.profile_handle().has_launch_sink();
        let (tok_tx, tok_rx) = std::sync::mpsc::channel::<(i32, Option<std::sync::mpsc::SyncSender<()>>)>();
        let result_slot = Arc::new(Mutex::new(None::<(Result<GenReport, String>, Option<VisionReport>)>));

        let r_out = Arc::clone(&result_slot);
        let mut p = params.clone();
        if !self.speculative_enabled {
            p.non_speculative = true;
        }
        let req_images = std::mem::take(&mut self.pending_images);
        self.last_vision_report = None;
        let job = LaneJob {
            id: 0,
            prompt: prompt_ids.to_vec(),
            params: p,
            images: (!req_images.is_empty()).then_some(req_images),
            audio: None,
            cancel: Arc::clone(&cancel_arc),
            out: Box::new(move |ev| {
                if let Some(tok) = ev.as_token() {
                    let (ack, heard) = std::sync::mpsc::sync_channel(1);
                    if tok_tx.send((tok, at_once.then_some(ack))).is_ok() && at_once {
                        let _ = crate::threads::recv(&heard);
                    }
                } else if let LaneOut::Done(d) = ev {
                    *r_out.lock().unwrap() = Some((d.report, d.vision));
                }
            }),
        };

        let job = reported_job(job, live, METHOD);

        let mut cfg = self.scheduler_cfg;
        if !self.speculative_enabled {
            cfg.builtin_mtp_depth = 0;
            cfg.prompt_lookup_max = 0;
        }
        let spec_on = self.speculative_enabled;
        let decoder_dim = self.spec.hidden as usize;
        let cluster = &mut self.cluster;
        let drafter = self.drafter.as_mut();
        let prefix = &mut self.prefix;
        let pace = &mut self.pace;
        let vision_rt = match (self.vision_spec.as_ref(), self.vision_limits) {
            (Some(spec), Some(limits)) => Some(VisionRuntime {
                spec,
                limits,
                decoder_dim,
                kept: &mut self.kept_images,
            }),
            _ => None,
        };

        let sched_res = crate::threads::scope_result(|s| {
            let worker = s.spawn(move || {
                if spec_on {
                    serve_single_with_vision(cluster, drafter, cfg, job, prefix, pace, vision_rt)
                } else {
                    serve_single_with_vision(
                        cluster,
                        &mut NullDrafter,
                        cfg,
                        job,
                        prefix,
                        pace,
                        vision_rt,
                    )
                }
            });

            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    cancel_arc.store(true, Ordering::Relaxed);
                }
                match tok_rx.recv_timeout(std::time::Duration::from_millis(10)) {
                    Ok(first) => {
                        for (tok, ack) in std::iter::once(first).chain(tok_rx.try_iter()) {
                            on_token(tok);
                            if let Some(ack) = ack {
                                let _ = ack.send(());
                            }
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if worker.is_finished() {
                            for (tok, ack) in tok_rx.try_iter() {
                                on_token(tok);
                                if let Some(ack) = ack {
                                    let _ = ack.send(());
                                }
                            }
                            break;
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            crate::threads::wait(worker)
                .unwrap_or_else(|_| Err("NemoChonk scheduler thread panicked".into()))
        });

        sched_res?;
        let (out, vrep) = result_slot
            .lock()
            .unwrap()
            .take()
            .unwrap_or_else(|| (Err("NemoChonk generation ended without a Done event".into()), None));
        if self.profile_exact {
            if let Ok(r) = &out {
                crate::log_behind!(
                    "[PROFILE decode] steps={} drafted={} accepted={} mean_accepted={:.4} tokens_per_step={:.4} ms_per_step={:.4}",
                    r.launches, r.drafted, r.draft_accepted,
                    r.draft_accepted as f64 / r.launches.max(1) as f64, r.tokens_per_launch, r.ms_per_step,
                );
            }
        }
        self.last_vision_report = vrep;
        out
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        let feed = &mut ReportedFeed::new(feed, Arc::clone(&self.cluster.live), METHOD);
        let decoder_dim = self.spec.hidden as usize;
        let vision_rt = match (self.vision_spec.as_ref(), self.vision_limits) {
            (Some(spec), Some(limits)) => Some(VisionRuntime {
                spec,
                limits,
                decoder_dim,
                kept: &mut self.kept_images,
            }),
            _ => None,
        };
        if self.speculative_enabled {
            serve_lane_feed_with_vision(
                &mut self.cluster,
                self.drafter.as_mut(),
                self.scheduler_cfg,
                feed,
                &mut self.prefix,
                &mut self.pace,
                vision_rt,
            )
            .map(|_| ())
        } else {
            let mut k0_cfg = self.scheduler_cfg;
            k0_cfg.builtin_mtp_depth = 0;
            k0_cfg.prompt_lookup_max = 0;
            serve_lane_feed_with_vision(
                &mut self.cluster,
                &mut NullDrafter,
                k0_cfg,
                feed,
                &mut self.prefix,
                &mut self.pace,
                vision_rt,
            )
            .map(|_| ())
        }
    }

    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(self.cluster.live.profile_handle())
    }

    fn before_release(&mut self) {
        let _ = self.cluster.close_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::prefill_cache::POOL_PAGES;
    use crate::engine::nemochonk::cards::prefill_cache::{MixerSplit, TileOptions};
    use crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH;

    #[test]
    fn alias_planner_qualifies_real_nano_1card_and_flash_4cards_and_refuses_bad_configs() {
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let nano_budget = vec![CardBudget::test_hl225(PciAddr::parse("01:00.0").unwrap())];
        let plan_n = plan_from_spec(
            &nano,
            "01:00.0",
            1_048_576,
            1,
            256,
            true,
            DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH },
            &TransportConfig::default(),
            Some(nano_budget),
        )
        .unwrap();
        assert_eq!(plan_n.cards.len(), 1);
        assert_eq!(plan_n.transport, TransportKind::SingleCard);
        assert!(plan_n.ledger[0] > 55u64 << 30);

        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let flash_cards = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0").unwrap();
        let flash_budgets: Vec<_> = flash_cards.into_iter().map(CardBudget::test_hl225).collect();
        let plan_f = plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            1_048_576,
            4,
            256,
            true,
            DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH },
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap();
        assert_eq!(plan_f.cards.len(), 4);
        assert_eq!(plan_f.transport, TransportKind::HostMemory);

        // Network firmware without opt-in flag MUST be refused before card open!
        let net_cfg = TransportConfig { kind: TransportKind::NicWtd, ..Default::default() };
        assert!(plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            8192,
            1,
            256,
            false,
            DrafterKind::None,
            &net_cfg,
            Some(flash_budgets.clone()),
        )
        .unwrap_err()
        .contains("off by default"));

        // Zero lanes MUST be refused before card open; > 16 lanes are admitted when HBM allows
        // and refused with exact HBM numbers when exceeded.
        assert!(plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            8192,
            0,
            NEMOCHONK_TILE_ROWS,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap_err()
        .contains("at least 1 lane"));

        let plan_f20 = plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            8192,
            20,
            NEMOCHONK_TILE_ROWS,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap();
        assert_eq!(plan_f20.placement.lanes, 20);

        assert!(plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            1_048_576,
            200,
            NEMOCHONK_TILE_ROWS,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap_err()
        .contains("largest fitting lower width="));

        // Up to 8 lanes on Flash at 131,072 ctx must plan cleanly.
        let plan_f8 = plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            131_072,
            8,
            NEMOCHONK_TILE_ROWS,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap();
        assert_eq!(plan_f8.placement.lanes, 8);

        // Context exceeding model limit MUST be refused!
        assert!(plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            2_000_000,
            1,
            256,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets),
        )
        .unwrap_err()
        .contains("outside model range"));
    }

    /// `--lm-head bf16` reaches the formats as a named one: beside a variable that names FP8 the load is refused,
    /// and without the option the variable decides (#1338).
    #[test]
    fn a_named_bf16_output_layer_is_not_an_unnamed_one() {
        use crate::engine::lm_head::LmHeadPrecision as Head;
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let load = |named: Option<Head>, variable: &str| {
            let mut cfg = Qwen3Config::new("model".into(), "kernels".into());
            (cfg.lm_head, cfg.lm_head_named) = (named.unwrap_or_default(), named.is_some());
            let set = FormatSettings { target_head: Some(variable.into()), ..FormatSettings::default() };
            StageFormats::of_named(&flash, WeightPrecision::Auto, set, &named_parts(&cfg)).map(|(f, _)| f.target_head)
        };
        assert!(load(Some(Head::Bf16), "fp8").unwrap_err().contains("--lm-head"));
        assert!(load(Some(Head::Fp8), "bf16").unwrap_err().contains("--lm-head"));
        for (named, variable, runs) in [
            (None, "fp8", DensePrecision::Fp8),
            (None, "bf16", DensePrecision::Bf16),
            (Some(Head::Bf16), "bf16", DensePrecision::Bf16),
            (Some(Head::Fp8), "fp8", DensePrecision::Fp8),
        ] {
            assert_eq!(load(named, variable), Ok(runs), "{named:?} beside {variable}");
        }
    }

    /// The memory of a load is planned in the formats its `--precision` asks for, and what no
    /// Direct NemoChonk load runs is refused before a checkpoint is read.
    #[test]
    fn a_load_is_planned_in_the_formats_of_its_precision() {
        use crate::engine::lm_head::LmHeadPrecision as Head;
        use WeightPrecision as P;
        for word in [P::Auto, P::Bf16, P::HybridMoeFp8, P::Fp8, P::Fp8All] {
            assert_eq!(admitted_words(word, Head::Bf16), Ok(()), "{word:?}");
        }
        assert!(admitted_words(P::Lbf16, Head::Bf16).unwrap_err().contains("lbf16"));
        assert_eq!(admitted_words(P::Fp8, Head::Fp8), Ok(()));
        assert!(admitted_words(P::Fp8, Head::Fp8Amax).unwrap_err().contains("--lm-head"));

        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let cards = "01:00.0,02:00.0,03:00.0,04:00.0";
        let plan = |word, lanes: usize, ctx: u64| {
            let (formats, _) = StageFormats::of_load(&flash, word, FormatSettings::default()).unwrap();
            let budgets = parse_pci_list(cards).unwrap().into_iter().map(CardBudget::test_hl225).collect();
            plan_load(
                &flash,
                cards,
                ctx,
                lanes,
                NEMOCHONK_TILE_ROWS,
                crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
                true,
                DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH },
                None,
                None,
                &TransportConfig::default(),
                Some(budgets),
                &formats,
            )
        };
        // What FP8 frees on a card is room for users: at the longest context six of them fit where
        // BF16, and the experts alone in FP8, hold five. Every stage's arena fits its card in each.
        let drafter = DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH };
        for lanes in 1..=8usize {
            for (word, most) in [(P::Bf16, 5), (P::HybridMoeFp8, 5), (P::Fp8, 6)] {
                let planned = plan(word, lanes, 1_048_576);
                assert_eq!(planned.is_ok(), lanes <= most, "{word:?}, {lanes} lanes: {:?}", planned.as_ref().err());
                let Ok(p) = planned else { continue };
                let (formats, _) = StageFormats::of_load(&flash, word, FormatSettings::default()).unwrap();
                let mut state = flash.default_state_opts(1_048_576, lanes as u64);
                state.include_mtp = true;
                state.spec_extra_recurrent_slots = 1;
                state.spec_extra_conv_slots = drafter.max_draft_k() as u64;
                for stage in &p.placement.stages {
                    crate::engine::nemochonk::cards::stage_loader::StageArenaPlan::plan_with_formats(
                        &flash,
                        &p.placement,
                        stage,
                        state,
                        NEMOCHONK_TILE_ROWS,
                        2,
                        4,
                        &formats,
                    )
                    .unwrap_or_else(|e| panic!("{word:?}, {lanes} lanes, stage {}: {e}", stage.rank));
                }
            }
        }
        for (lanes, ctx) in [(1, 8_192), (1, 1_048_576), (4, 262_144), (8, 131_072)] {
            let weights = |word| plan(word, lanes, ctx).unwrap().ledger[0];
            // no word and `bf16` are one plan, and `fp8-all` is `fp8`
            assert_eq!(weights(P::Auto), weights(P::Bf16));
            assert_eq!(weights(P::Fp8All), weights(P::Fp8));
            // the experts take as many bytes in either form; the dense blocks, the shared experts and
            // the recurrent mixers' wide products are half of theirs
            assert_eq!(weights(P::HybridMoeFp8), weights(P::Bf16), "{lanes} lanes, {ctx}");
            let saved = weights(P::HybridMoeFp8).saturating_sub(weights(P::Fp8));
            assert!((11_410_000_000..11_420_000_000).contains(&saved), "{lanes} lanes, {ctx}: {saved}");
            // every card of every plan holds its stage
            for word in [P::Bf16, P::HybridMoeFp8, P::Fp8] {
                let p = plan(word, lanes, ctx).unwrap();
                assert!(p.placement.stages.iter().all(|s| s.total_hbm_bytes <= 96 << 30), "{word:?} {lanes} lanes, {ctx}");
            }
        }
    }

    /// A load is placed in the formats that were named, and in those of the file or BF16 where none was: with
    /// every count of slots and cards, every context and every size of card alike, or it is refused with a reason.
    // No number format is a function of slots, cards, context or free memory.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn no_layout_moves_a_format() {
        use crate::engine::nemochonk::spec::tests::{make_index_json, FLASH_PARAMS, NANO_PARAMS};
        use crate::engine::shared::spec::{SpecConfig, SpecMethod};
        use crate::engine::step_opts::DraftHead;
        use WeightPrecision as P;
        let root = std::env::temp_dir().join(format!("gaudium-nemo-named-{}", std::process::id()));
        let own = || SpecConfig { method: SpecMethod::Mtp { tree: None, reference: Vec::new(), draft_vocab: 0 }, draft_k: vec![] };
        let words = [(None, "file bf16 bf16"), (Some(P::Bf16), "file bf16 bf16"), (Some(P::HybridMoeFp8), "fp8-v2 bf16 bf16"), (Some(P::Fp8), "fp8-v2 fp8 fp8")];
        let heads = [None, Some(DraftHead::Bf16), Some(DraftHead::Fp8), Some(DraftHead::Fp8Groups)];
        let layouts = [
            (1, 1, 32_768, 96), (1, 1, 262_144, 96), (1, 1, 1_048_576, 96), (1, 1, 262_144, 80), (1, 2, 131_072, 96), (1, 3, 32_768, 96),
            (1, 4, 65_536, 96), (1, 8, 32_768, 96), (2, 1, 262_144, 96), (4, 1, 262_144, 96), (4, 1, 1_048_576, 96), (4, 1, 262_144, 72),
            (4, 2, 262_144, 96), (4, 4, 262_144, 96), (4, 16, 65_536, 96),
        ];
        let mut asked = Vec::new();
        for (name, params) in [("nano", NANO_PARAMS), ("flash", FLASH_PARAMS)] {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let spec = NemoChonkSpec::from_params_json(params).unwrap();
            std::fs::write(dir.join("params.json"), params).unwrap();
            std::fs::write(dir.join("consolidated.safetensors.index.json"), make_index_json(&spec.all_tensors(), None)).unwrap();
            asked.extend(layouts.iter().map(|&l| (name, dir.clone(), l)));
        }
        let place = |(name, dir, (cards, lanes, ctx, gib)): &(&str, std::path::PathBuf, (usize, u64, u64, u64))| {
            let (mut wrong, mut placed) = (Vec::new(), 0);
            let pcis = ["01:00.0", "02:00.0", "03:00.0", "04:00.0"][..*cards].join(",");
            for (word, parts) in words {
                for drafts in [false, true] {
                    for head in heads.into_iter().filter(|h| drafts || h.is_none()) {
                        let mut cfg = Qwen3Config::new(dir.clone(), "kernels".into());
                        cfg.precision = word.unwrap_or(P::Auto);
                        (cfg.cards, cfg.lanes, cfg.max_ctx) = (Some(pcis.clone()), *lanes, *ctx);
                        cfg.spec = drafts.then(own);
                        cfg.step.draft_head = head;
                        let budgets = parse_pci_list(&pcis).unwrap().into_iter().map(|pci| {
                            let mut b = CardBudget::test_hl225(pci);
                            b.usable_hbm_bytes = b.usable_hbm_bytes.min(gib << 30);
                            b
                        }).collect();
                        let what = format!("{name}, {cards} cards, {lanes} x {ctx}, {gib} GiB, {word:?}, drafts {drafts}, head {head:?}");
                        match place_load(&cfg, None, name, false, Some(budgets)) {
                            Err(e) if e.trim().is_empty() => wrong.push(format!("{what}: refused without a reason")),
                            Err(_) => {}
                            Ok(p) => {
                                placed += 1;
                                let got = p.formats.parts(p.nc_spec.vocab_size);
                                let of = |part: &str| got.iter().find(|(n, _)| *n == part).unwrap().1.clone();
                                let rest = ["attention", "latent", "target-head", "drafter-layers"].map(of);
                                let ran = (["experts", "dense+shared", "recurrent"].map(of).join(" "), of("draft-head"), of("drafter-experts"));
                                let want = (parts.to_owned(), head.map_or("bf16", DraftHead::word).to_owned(), "file".to_owned());
                                if ran != want || rest != ["bf16"; 4] {
                                    wrong.push(format!("{what}: runs {}", p.formats.describe(p.nc_spec.vocab_size)));
                                }
                                // (the workers resolve what they are told, not what their own layout suggests)
                                let sent = FormatSettings::from_fields(p.settings.fields().map(String::from));
                                assert_eq!(StageFormats::resolve(&p.nc_spec, sent.vars()), Ok(p.formats), "{what}");
                            }
                        }
                    }
                }
            }
            (wrong, placed)
        };
        let seen: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = asked.iter().map(|a| s.spawn(|| place(a))).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        std::fs::remove_dir_all(&root).unwrap();
        let wrong: Vec<_> = seen.iter().flat_map(|(w, _)| w.iter().map(String::as_str)).collect();
        assert!(wrong.is_empty(), "{} loads run a format nobody named:\n{}", wrong.len(), wrong.join("\n"));
        let placed: usize = seen.iter().map(|(_, n)| n).sum();
        assert!(placed > 200, "{placed} loads placed");
    }

    #[test]
    fn generate_cancellable_streams_live_stops_on_cancel_and_reuses_prefix() {
        use std::os::unix::net::UnixStream;
        use std::path::PathBuf;
        use std::time::Duration;
        use crate::engine::nemochonk::block::{LaneStepSlice, TileArgs};
        use crate::engine::nemochonk::cards::transport::{
            CardSpan, SingleCardTransport, HBM_BASE, HBM_GUARD_BYTES,
        };
        use crate::engine::direct_close::Teardown;
        use crate::engine::nemochonk::cards::worker::{
            build_chain_rings, read_open_spec, serve_card_worker, CardStageBackend,
            WorkerHandle, WorkerOpenSpec,
        };

        struct SlowDeterministicStage {
            delay: Duration,
            lane_tokens: Vec<Vec<i32>>,
            checkpoints: Vec<std::collections::BTreeMap<u64, Vec<i32>>>,
        }
        impl SlowDeterministicStage {
            fn pred(&self, hist: &[i32]) -> i32 {
                let s: i64 = hist.iter().enumerate().map(|(i, &t)| (i as i64 + 1) * (t as i64 + 3)).sum();
                ((s.abs() as usize) % 29 + 3) as i32
            }
        }
        impl CardStageBackend for SlowDeterministicStage {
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
                std::thread::sleep(self.delay);
                let mut out = Vec::new();
                let mut cursor = 0usize;
                for s in slices {
                    let rows = s.row_count as usize;
                    for r in 0..rows {
                        let pos = (s.start_pos + r as u64) as usize;
                        self.lane_tokens[s.lane].truncate(pos);
                        self.lane_tokens[s.lane].push(input_tokens[cursor + r]);
                        out.push(self.pred(&self.lane_tokens[s.lane]));
                    }
                    cursor += rows;
                }
                Ok(out)
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                for (r, &tok) in input_tokens.iter().take(tile.active_rows as usize).enumerate() {
                    let pos = (tile.start_pos + r as u64) as usize;
                    self.lane_tokens[tile.lane].truncate(pos);
                    self.lane_tokens[tile.lane].push(tok);
                }
                Ok(Some(self.pred(&self.lane_tokens[tile.lane])))
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_tokens[lane].clear();
                self.checkpoints[lane].clear();
                Ok(())
            }
            fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
                self.lane_tokens[lane].truncate(accepted_pos as usize);
                Ok(())
            }
            fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let ckpts = &mut self.checkpoints[lane];
                ckpts.insert(pos, self.lane_tokens[lane][..pos as usize].to_vec());
                crate::engine::nemochonk::runtime::scheduler::prune_checkpoint_keys(
                    ckpts,
                    crate::engine::nemochonk::runtime::scheduler::MAX_LANE_READ_CHECKPOINTS,
                );
                Ok(())
            }
            fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
                let saved = self.checkpoints[lane]
                    .get(&pos)
                    .cloned()
                    .ok_or_else(|| format!("missing checkpoint at pos {pos}"))?;
                self.lane_tokens[lane] = saved;
                self.checkpoints[lane].retain(|&k, _| k <= pos);
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let pci = PciAddr::parse("52:00.0").unwrap();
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
            let backend = SlowDeterministicStage {
                delay: Duration::from_millis(15),
                lane_tokens: vec![Vec::new()],
                checkpoints: vec![std::collections::BTreeMap::new()],
            };
            serve_card_worker(&mut child_sock, &open, "gen-cancel", backend, SingleCardTransport::new())
        });
        let cluster = CardCluster::start_with(
            vec![(spec, parent_sock, WorkerHandle::Thread(Some(handle)))],
            rings,
            Teardown::default(),
            Duration::from_secs(5),
        )
        .unwrap();
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let model_spec = ModelSpec::from_nemochonk_spec(nano);
        let mut sched = SchedulerConfig::for_cluster(1, 4096, 16, 1);
        sched.enable_prefix_reuse = true;
        let mut eng = NemoChonkEngine::new(model_spec, cluster, Box::new(NullDrafter), sched, [0; 5]);

        // 1. Live streaming + mid-stream cancel stops far before max_new=40.
        let cancel = AtomicBool::new(false);
        let mut streamed = Vec::new();
        let params = GenParams { max_new: 40, stop_on_eos: false, ..GenParams::default() };
        let res = eng.generate_cancellable(&[5, 6, 7, 8], &params, Some(&cancel), &mut |tok| {
            streamed.push(tok);
            if streamed.len() >= 2 {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        // (the server ends replies this way for stop strings and thinking budgets)
        let cut = res.expect("a cancelled reply ends with its report");
        assert!(cut.stopped_by_cancel && !cut.stopped_by_eos);
        assert_eq!(cut.generated_tokens, streamed);
        assert!(streamed.len() >= 2 && streamed.len() < 10, "expected early cancel stop, got {} tokens", streamed.len());

        // 2. Clean recovery + 1-lane prefix reuse on exact extension.
        let p1 = vec![5, 6, 7, 8, 9];
        let mut out1 = Vec::new();
        let rep1 = eng
            .generate_cancellable(
                &p1,
                &GenParams { max_new: 4, stop_on_eos: false, ..GenParams::default() },
                None,
                &mut |t| out1.push(t),
            )
            .unwrap();
        assert_eq!(out1, rep1.generated_tokens);
        // the cut reply's prompt was read whole: its end is a position to resume from
        assert_eq!(rep1.reused_tokens, 4);
        assert!(!rep1.stopped_by_cancel);

        let mut p2 = p1.clone();
        p2.extend_from_slice(&rep1.generated_tokens);
        p2.extend_from_slice(&[11, 12]);
        let mut out2 = Vec::new();
        let rep2 = eng
            .generate_cancellable(
                &p2,
                &GenParams { max_new: 4, stop_on_eos: false, ..GenParams::default() },
                None,
                &mut |t| out2.push(t),
            )
            .unwrap();
        assert_eq!(out2, rep2.generated_tokens);
        // Under the READ-only prompt checkpoint rule, Turn 2 resumes Turn 1's READ prompt-end
        // checkpoint (`p1.len()`) and re-reads Turn 1's reply via `RunTile`.
        assert_eq!(rep2.reused_tokens, p1.len() as u64, "expected 1-lane READ prompt checkpoint reuse");
        eng.before_release();
    }

    #[test]
    fn prefill_tile_env_parser_and_preopen_fail_closed() {
        assert_eq!(parse_prefill_tile_rows(None).unwrap(), 1_024);
        assert_eq!(parse_prefill_tile_rows(Some("")).unwrap(), 1_024);
        assert_eq!(parse_prefill_tile_rows(Some("  ")).unwrap(), 1_024);
        assert_eq!(parse_prefill_tile_rows(Some("1024")).unwrap(), 1_024);
        assert_eq!(parse_prefill_tile_rows(Some("2048")).unwrap(), 2_048);
        assert_eq!(parse_prefill_tile_rows(Some("4096")).unwrap(), 4_096);
        assert_eq!(parse_prefill_tile_rows(Some("8192")).unwrap(), 8_192);
        for bad in ["0", "512", "1536", "3072", "16384", "-1024", "abc"] {
            assert!(
                parse_prefill_tile_rows(Some(bad)).is_err(),
                "parse_prefill_tile_rows({bad:?}) must fail closed"
            );
        }

        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let nano_budget = vec![CardBudget::test_hl225(PciAddr::parse("01:00.0").unwrap())];
        let flash_budgets: Vec<CardBudget> = ["01:00.0", "02:00.0", "03:00.0", "04:00.0"]
            .iter()
            .map(|p| CardBudget::test_hl225(PciAddr::parse(p).unwrap()))
            .collect();

        // Nano (1 card): T=2048 fits full 1M; T=4096 fits up to 262K and fails closed at 1M
        // (1-card 40-block command-page pool exceeds 32,766 pages at T=4096 + 1M).
        let pn_2048 = plan_from_spec(
            &nano,
            "01:00.0",
            1_048_576,
            1,
            2_048,
            true,
            DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
            &TransportConfig::default(),
            Some(nano_budget.clone()),
        )
        .expect("Nano 1M T=2048 must succeed");
        assert!(pn_2048.placement.stages[0].fits());

        let pn_4096_256k = plan_from_spec(
            &nano,
            "01:00.0",
            262_144,
            1,
            4_096,
            true,
            DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
            &TransportConfig::default(),
            Some(nano_budget.clone()),
        )
        .expect("Nano 262K T=4096 must succeed");
        assert!(pn_4096_256k.placement.stages[0].fits());

        let pn_4096_1m_err = plan_from_spec(
            &nano,
            "01:00.0",
            1_048_576,
            1,
            4_096,
            true,
            DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
            &TransportConfig::default(),
            Some(nano_budget),
        )
        .unwrap_err();
        assert!(
            pn_4096_1m_err.contains("command pages"),
            "Nano 1M T=4096 must fail closed on command pages before card open, got: {pn_4096_1m_err}"
        );

        // Flash (4 cards): BOTH T=2048 and T=4096 plan cleanly across 8K..1M (1 and 4 lanes).
        for &tile in &[2_048u32, 4_096u32] {
            for lanes in [1usize, 4usize] {
                let pf = plan_from_spec(
                    &flash,
                    "01:00.0,02:00.0,03:00.0,04:00.0",
                    1_048_576,
                    lanes,
                    tile,
                    true,
                    DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
                    &TransportConfig::default(),
                    Some(flash_budgets.clone()),
                )
                .unwrap_or_else(|e| panic!("Flash 1M lanes={lanes} T={tile}: {e}"));
                assert!(pf.placement.stages.iter().all(|s| s.fits()));
            }
        }

        // Unsupported tile_rows MUST fail closed BEFORE opening any card.
        for bad_tile in [0u32, 4_097, 8_192] {
            assert!(
                plan_from_spec(
                    &flash,
                    "01:00.0,02:00.0,03:00.0,04:00.0",
                    8_192,
                    1,
                    bad_tile,
                    false,
                    DrafterKind::None,
                    &TransportConfig::default(),
                    Some(flash_budgets.clone()),
                )
                .is_err(),
                "plan_from_spec must refuse tile_rows={bad_tile}"
            );
        }

        // Tight HBM budget that fits T=1024 but overflows T=4096 MUST fail closed before card open.
        let p1024 = plan_from_spec(
            &flash,
            "01:00.0,02:00.0,03:00.0,04:00.0",
            1_048_576,
            1,
            1_024,
            false,
            DrafterKind::None,
            &TransportConfig::default(),
            Some(flash_budgets.clone()),
        )
        .unwrap();
        let tight_hbm = p1024
            .placement
            .stages
            .iter()
            .map(|s| s.total_hbm_bytes)
            .max()
            .unwrap()
            + (256 << 20);
        let tight_budgets: Vec<CardBudget> = flash_budgets
            .into_iter()
            .map(|mut b| {
                b.usable_hbm_bytes = tight_hbm;
                b
            })
            .collect();
        assert!(
            plan_from_spec(
                &flash,
                "01:00.0,02:00.0,03:00.0,04:00.0",
                1_048_576,
                1,
                4_096,
                false,
                DrafterKind::None,
                &TransportConfig::default(),
                Some(tight_budgets),
            )
            .is_err(),
            "tight HBM budget must fail closed on T=4096 before card open"
        );
    }

    #[test]
    fn adaptive_tile_policy_and_h64_preopen_planning_nano_and_flash() {
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let nano_budget = vec![CardBudget::test_hl225(PciAddr::parse("01:00.0").unwrap())];
        let flash_budgets: Vec<CardBudget> = ["01:00.0", "02:00.0", "03:00.0", "04:00.0"]
            .iter()
            .map(|p| CardBudget::test_hl225(PciAddr::parse(p).unwrap()))
            .collect();

        // 1. Policy parser accepts 1024/2048/4096/auto and fails closed on everything else.
        assert_eq!(parse_prefill_tile_policy(None).unwrap(), PrefillTilePolicy::Fixed(1_024));
        assert_eq!(parse_prefill_tile_policy(Some("auto")).unwrap(), PrefillTilePolicy::Auto);
        assert_eq!(parse_prefill_tile_policy(Some(" AUTO ")).unwrap(), PrefillTilePolicy::Auto);
        assert_eq!(parse_prefill_tile_policy(Some("2048")).unwrap(), PrefillTilePolicy::Fixed(2_048));
        assert_eq!(parse_prefill_tile_policy(Some("4096")).unwrap(), PrefillTilePolicy::Fixed(4_096));
        assert_eq!(parse_prefill_tile_policy(Some("8192")).unwrap(), PrefillTilePolicy::Fixed(8_192));
        for bad in ["512", "3072", "16384", "adaptive", "0"] {
            assert!(parse_prefill_tile_policy(Some(bad)).is_err(), "bad policy {bad}");
        }

        // 2. Per-prompt adaptive tile width rules (4-card Flash vs 1-card Nano; NEVER selects 4096).
        // 4-card Flash: <=32K -> 1024 (avoids pipeline bubble), >32K -> 2048 (capped at 2048).
        assert_eq!(adaptive_prompt_tile_rows(8_192, 4_096, 4), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(16_384, 4_096, 4), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(32_768, 4_096, 4), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(32_769, 4_096, 4), 2_048);
        assert_eq!(adaptive_prompt_tile_rows(65_536, 4_096, 4), 2_048);
        assert_eq!(adaptive_prompt_tile_rows(131_072, 4_096, 4), 2_048);
        assert_eq!(adaptive_prompt_tile_rows(1_048_576, 4_096, 4), 2_048);

        // 1-card Nano: always stays at 1024 under auto (avoids multi-bucket wide_moe_cache thrashing).
        assert_eq!(adaptive_prompt_tile_rows(1_024, 4_096, 1), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(8_192, 4_096, 1), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(32_768, 4_096, 1), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(131_072, 4_096, 1), 1_024);
        assert_eq!(adaptive_prompt_tile_rows(1_048_576, 4_096, 1), 1_024);

        // 3. Auto arena tile width selection NEVER picks 4096 and respects 2*prefill + all_moe + reserve <= 32,766:
        // Nano (1c, H=32 and H=64): stays at 1024 across all contexts.
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &nano, 1, 8_192, 1, 32).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &nano, 1, 262_144, 1, 32).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &nano, 1, 1_048_576, 1, 32).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &nano, 1, 131_072, 1, 64).unwrap(), 1_024);
        // Flash (4c, H=32): 1024 at <=32K, 2048 at 64K..262K (zero multi-bucket eviction), 1024 at 1M.
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 32_768, 1, 32).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 65_536, 1, 32).unwrap(), 2_048);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 131_072, 1, 32).unwrap(), 2_048);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 262_144, 1, 32).unwrap(), 2_048);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 1_048_576, 1, 32).unwrap(), 1_024);
        // Flash (4c, H=64): 1024 throughout, two context lengths do not fit beside its experts.
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 32_768, 1, 64).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 131_072, 1, 64).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 262_144, 1, 64).unwrap(), 1_024);
        assert_eq!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 1_048_576, 1, 64).unwrap(), 1_024);
        // Invalid slot_h fails closed pre-open.
        assert!(resolve_arena_tile_rows_for_spec(PrefillTilePolicy::Auto, &flash, 4, 1_048_576, 1, 128).is_err());

        // 3b. GAUDIUM_NEMO_PREFILL_POOL_PIN=0|1 fail-closed parser & single-active-bucket TILE=auto unlock:
        assert!(!parse_prefill_pool_pin(None).unwrap());
        assert!(!parse_prefill_pool_pin(Some("")).unwrap());
        assert!(!parse_prefill_pool_pin(Some("0")).unwrap());
        assert!(parse_prefill_pool_pin(Some("1")).unwrap());
        for bad in ["2", "true", "false", "yes", "on", "-1", "auto"] {
            assert!(parse_prefill_pool_pin(Some(bad)).is_err(), "bad pool_pin {bad}");
        }
        // Under pool_pin=true, single-active-bucket fit unlocks T=2048 across 8K..1M on BOTH Nano & Flash
        // (and T=4096 where 1*prefill_p + all_moe_p + 2048 <= 32,766 cleanly fits with 0 wide_moe evictions):
        let options = |slot_h, pool_pin, split| PrefillOptions {
            tiles: TileOptions { slot_h, pool_pin, split, ..Default::default() },
            ..Default::default()
        };
        let (off, pieces) = (MixerSplit::Off, MixerSplit::Loop);
        for (spec, cards, ctx, slot_h, pin, split, rows) in [
            (&nano, 1, 131_072u64, 32u32, true, off, 4_096u32),
            (&nano, 1, 1_048_576, 32, true, off, 2_048),
            (&flash, 4, 32_768, 32, true, off, 1_024),
            (&flash, 4, 1_048_576, 32, true, off, 2_048),
            (&flash, 4, 1_048_576, 64, true, off, 2_048),
            // mixers in pieces: 2,048 rows without the pin, 4,096 up to 1M with it
            (&flash, 4, 131_072, 64, false, pieces, 2_048),
            (&nano, 1, 8_192, 32, true, pieces, 4_096),
            (&nano, 1, 262_144, 32, true, pieces, 4_096),
            (&nano, 1, 1_048_576, 32, true, pieces, 4_096),
            (&flash, 4, 32_768, 32, true, pieces, 1_024),
            (&flash, 4, 65_536, 32, true, pieces, 2_048),
            (&flash, 4, 131_072, 32, true, pieces, 4_096),
            (&flash, 4, 262_144, 32, true, pieces, 4_096),
            (&flash, 4, 1_048_576, 32, true, pieces, 4_096),
            (&flash, 4, 1_048_576, 64, true, pieces, 4_096),
            // slots of 64 rows as well: 8,192 rows where the experts of the stage leave the pages
            (&nano, 1, 8_192, 64, true, pieces, 8_192),
            (&nano, 1, 131_072, 64, true, pieces, 8_192),
            (&nano, 1, 262_144, 64, true, pieces, 8_192),
            (&nano, 1, 1_048_576, 64, true, pieces, 4_096),
            (&flash, 4, 262_144, 64, true, pieces, 4_096),
        ] {
            let got = arena_tile_rows(PrefillTilePolicy::Auto, spec, cards, ctx, 1, options(slot_h, pin, split)).unwrap();
            assert_eq!(got, rows, "{cards} cards, {ctx}, H={slot_h}, pin {pin}, {split:?}");
        }
        for (slot_h, pin, split, ok) in [(64, true, pieces, true), (32, true, pieces, false), (64, false, pieces, false), (64, true, off, false)] {
            let got = arena_tile_rows(PrefillTilePolicy::Fixed(8_192), &nano, 1, 262_144, 1, options(slot_h, pin, split));
            assert_eq!(got.is_ok(), ok, "{got:?}");
        }
        for (left, cap, cards, rows) in [(8_192, 8_192, 1, 8_192), (4_096, 8_192, 1, 4_096), (262_144, 8_192, 4, 8_192), (131_072, 8_192, 4, 4_096)] {
            assert_eq!(adaptive_prompt_tile_rows_with_pool_pin(left, cap, cards, true), rows);
        }
        // The pages of the session decide: the widest tile a stage is given is the one whose prompt
        // program, experts and reserve its pages hold, to the page.
        {
            use crate::engine::nemochonk::cards::prefill_cache::{pool_pages, StagePages};
            let with = |pool| {
                let mut o = options(64, true, pieces);
                o.tiles.pool_pages = pool;
                o
            };
            let common = with(POOL_PAGES);
            assert_eq!(arena_tile_rows(PrefillTilePolicy::Auto, &nano, 1, 1_048_576, 1, common).unwrap(), 4_096);
            // In the wide command area tiles of 1,024 rows stay resident beside the wide ones, and
            // the pages of both decide at every context length, to the page.
            let wide = pool_pages(96 << 20);
            let users = |spec, cards, ctx, lanes, pool| arena_tile_choice(PrefillTilePolicy::Auto, spec, cards, ctx, lanes, with(pool)).unwrap();
            let choice = |spec, cards, ctx, pool| users(spec, cards, ctx, 1, pool);
            for ctx in [8_192u64, 262_144, 1_048_576] {
                let both = |rows, pool| {
                    let of = |rows| stage_pages(&nano, 0..nano.blocks.len(), rows, ctx, with(pool)).unwrap();
                    let (full, narrow) = (of(rows), of(1_024));
                    full.prefill + full.all_moe + narrow.prefill + narrow.all_moe + TWO_WIDTH_RESERVE_PAGES
                };
                // (the area as the card has it holds both widths up to 262,144 tokens; at the longest
                // context the prompt programs are larger and a narrower width is chosen)
                let need = both(4_096, wide);
                assert!(need > POOL_PAGES && (need <= wide) == (ctx <= 262_144), "{ctx}: {need}");
                assert_eq!(choice(&nano, 1, ctx, wide).0 == 4_096, need <= wide, "{ctx}");
                assert_eq!(choice(&nano, 1, ctx, need), (4_096, None), "{ctx}");
                let (rows, why) = choice(&nano, 1, ctx, need - 1);
                assert!(rows < 4_096 && (rows == 1_024) == why.is_some(), "{ctx}: {rows} {why:?}");
                // With one page more than the common area nothing wide fits: narrow tiles, and why.
                let (rows, why) = choice(&nano, 1, ctx, POOL_PAGES + 1);
                let (need, why) = (both(4_096, POOL_PAGES + 1), why.unwrap());
                assert_eq!(rows, 1_024, "{ctx}");
                assert!(why.contains(&format!("tiles of 4096 rows beside them need {need} command pages on stage 0, its session has {}", POOL_PAGES + 1)), "{why}");
            }
            assert_eq!(
                arena_tile_choice_for_route(PrefillTilePolicy::Auto, &flash, 4, 1_048_576, 1, with(wide), true).unwrap(),
                (4_096, None)
            );
            assert_eq!(choice(&flash, 4, 1_048_576, wide), (2_048, None));
            assert_eq!(two_width_reserve_pages(true), FOUR_STAGE_TWO_WIDTH_RESERVE_PAGES);
            assert_eq!(two_width_reserve_pages(false), TWO_WIDTH_RESERVE_PAGES);
            // Each user has prompt programs of both widths: every further one needs their pages
            // again, so a width that one user is given can be too much for several.
            {
                let ctx = 262_144;
                let of = |rows| stage_pages(&nano, 0..nano.blocks.len(), rows, ctx, with(wide)).unwrap();
                let (full, narrow) = (of(4_096), of(1_024));
                let need = |lanes: u64| lanes * (full.prefill + narrow.prefill) + full.all_moe + narrow.all_moe + TWO_WIDTH_RESERVE_PAGES;
                for lanes in 1..=4u64 {
                    assert_eq!(users(&nano, 1, ctx, lanes as usize, need(lanes)), (4_096, None), "{lanes}");
                    assert!(users(&nano, 1, ctx, lanes as usize, need(lanes) - 1).0 < 4_096, "{lanes}");
                }
                assert!(need(2) > need(1) && users(&nano, 1, ctx, 0, need(1)).0 == 4_096);
            }
            // Where two widths are resident the engine chooses the width unless one was asked for.
            for (word, two, common) in [
                (None, PrefillTilePolicy::Auto, PrefillTilePolicy::Fixed(1_024)),
                (Some(" "), PrefillTilePolicy::Auto, PrefillTilePolicy::Fixed(1_024)),
                (Some("1024"), PrefillTilePolicy::Fixed(1_024), PrefillTilePolicy::Fixed(1_024)),
                (Some("4096"), PrefillTilePolicy::Fixed(4_096), PrefillTilePolicy::Fixed(4_096)),
                (Some("auto"), PrefillTilePolicy::Auto, PrefillTilePolicy::Auto),
            ] {
                assert_eq!(tile_policy_of(word, with(wide).tiles), Ok(two), "{word:?}");
                for one in [with(POOL_PAGES).tiles, TileOptions { pool_pin: false, ..with(wide).tiles }] {
                    assert_eq!(tile_policy_of(word, one), Ok(common), "{word:?}");
                }
            }
            assert!(tile_policy_of(Some("3000"), with(wide).tiles).is_err());
            // Only a width the engine chose in the wide area is replaced by narrow tiles when memory is short.
            let tiles = |pool| with(pool).tiles;
            assert!(narrow_tiles_instead(PrefillTilePolicy::Auto, 4_096, tiles(wide)));
            assert!(!narrow_tiles_instead(PrefillTilePolicy::Auto, 1_024, tiles(wide)));
            assert!(!narrow_tiles_instead(PrefillTilePolicy::Auto, 4_096, tiles(POOL_PAGES)));
            assert!(!narrow_tiles_instead(PrefillTilePolicy::Fixed(4_096), 4_096, tiles(wide)));
            assert!(!narrow_tiles_instead(PrefillTilePolicy::Auto, 4_096, TileOptions { pool_pin: false, ..tiles(wide) }));
            let p = StagePages { prefill: POOL_PAGES - 4_096, one_moe: 300, all_moe: 8_400 };
            assert_eq!(wide_tile_room(p, 4_096, POOL_PAGES), Ok(()));
            assert_eq!(wide_tile_room(StagePages { prefill: p.prefill + 1, ..p }, 4_096, POOL_PAGES), Err(4_096));
            assert_eq!(wide_tile_room(StagePages { prefill: p.prefill + 1, ..p }, 4_096, POOL_PAGES + 1), Ok(()));
            assert_eq!(wide_tile_room(p, 8_192, POOL_PAGES), Err(8_400 + POOL_PIN_DECODE_RESERVE_PAGES));
            assert_eq!(wide_tile_room(p, 8_192, pool_pages(96 << 20)), Ok(()));
        }
        // Tiles of 4,096 rows at 1M: the pool holds the programs of a stage only in pieces.
        for (spec, blocks) in [(&nano, 0..nano.blocks.len()), (&flash, 32..48)] {
            let pages = |split| stage_pages(spec, blocks.clone(), 4_096, 1_048_576, options(32, true, split)).unwrap();
            let sum = |p: crate::engine::nemochonk::cards::prefill_cache::StagePages| p.prefill + p.all_moe + POOL_PIN_DECODE_RESERVE_PAGES;
            assert!(sum(pages(off)) > POOL_PAGES && sum(pages(pieces)) <= POOL_PAGES);
        }
        assert_eq!(adaptive_prompt_tile_rows_with_pool_pin(8_192, 2_048, 1, true), 2_048);
        assert_eq!(adaptive_prompt_tile_rows_with_pool_pin(8_192, 4_096, 1, true), 4_096);
        assert_eq!(adaptive_prompt_tile_rows_with_pool_pin(131_072, 2_048, 4, true), 2_048);

        // 4. H=64 explicit pre-open placement: Flash T=2048 & T=4096 fit 96 GiB across 1..4 lanes at 1M,
        //    and H=64 budgets larger V2 scratch than H=32 (because worst-case m_tot = n_slots * H grows +28.8%).
        for &tile in &[2_048u32, 4_096u32] {
            // (V2 experts: a load that runs everything in BF16 has no slots, its wide tiles take the same scratch at any height)
            let v2 = StageFormats::resolve(&flash, crate::engine::nemochonk::cards::stage_loader::FormatVars { moe_v2: Some("1"), ..Default::default() }).unwrap();
            let plan = |slot_h: u32| {
                plan_load(
                    &flash,
                    "01:00.0,02:00.0,03:00.0,04:00.0",
                    1_048_576,
                    1,
                    tile,
                    slot_h,
                    true,
                    DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
                    None,
                    None,
                    &TransportConfig::default(),
                    Some(flash_budgets.clone()),
                    &v2,
                )
                .unwrap()
            };
            let (p32, p64) = (plan(32), plan(64));
            assert!(p64.placement.stages.iter().all(|s| s.fits()));
            assert!(
                p64.placement.stages[0].scratch_bytes > p32.placement.stages[0].scratch_bytes,
                "Flash T={tile} H=64 scratch ({}) must cover larger m_tot than H=32 ({})",
                p64.placement.stages[0].scratch_bytes,
                p32.placement.stages[0].scratch_bytes,
            );
            // 4-lane 1M with H=64 also fits 96 GiB.
            let p64_4l = plan_from_spec_with_formats_and_slot_h(
                &flash,
                "01:00.0,02:00.0,03:00.0,04:00.0",
                1_048_576,
                4,
                tile,
                64,
                true,
                DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
                None,
                None,
                &TransportConfig::default(),
                Some(flash_budgets.clone()),
            )
            .unwrap();
            assert!(p64_4l.placement.stages.iter().all(|s| s.fits()));
        }
        // Nano T=2048 H=64 fits 1M; invalid slot_h fails closed pre-open.
        assert!(plan_from_spec_with_formats_and_slot_h(
            &nano,
            "01:00.0",
            1_048_576,
            1,
            2_048,
            64,
            true,
            DrafterKind::BuiltInMtp { depth: super::super::drafter::DEFAULT_MTP_DEPTH },
            None,
            None,
            &TransportConfig::default(),
            Some(nano_budget.clone()),
        )
        .is_ok());
        assert!(plan_from_spec_with_formats_and_slot_h(
            &nano,
            "01:00.0",
            8_192,
            1,
            1_024,
            48,
            false,
            DrafterKind::None,
            None,
            None,
            &TransportConfig::default(),
            Some(nano_budget),
        )
        .is_err());
    }
}
