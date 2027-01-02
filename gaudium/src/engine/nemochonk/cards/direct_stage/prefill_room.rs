//! Which prompt and wide expert programs a stage prepares at the start, keeps, and builds from one
//! another.
use super::*;
use crate::engine::nemochonk::cards::prefill_cache::{
    stage_pages, PrefillDonor, PrefillFixedKey, StagePages, TileOptions,
    POOL_PAGES, SHORT_TILE_ROWS,
};
use crate::engine::nemochonk::runtime::engine::{NEMOCHONK_TILE_ROWS, SUPPORTED_PREFILL_TILE_ROWS};
use std::sync::Arc;

/// A point in the session's actual command and run-table allocations. The allocator counts
/// shared owners once. Kernel windows reduce the available pool as more code is staged.
pub(super) fn record_pool(rank: usize, event: &str, session: &DagSession) {
    let footprint = session.command_footprint();
    write_stage_stderr_line(&format!(
        "[PROFILE command_pool stage {rank}] event={event} used={} free={} total={} windows={} table_free={} table_total={} table_extent={}\n",
        footprint.command_pages, session.free_command_pages(), session.total_command_pages(),
        footprint.kernel_windows, session.free_compact_table_runs(), session.total_compact_table_runs(),
        session.largest_compact_table_runs(),
    ));
}

/// Report a completed group *before* inserting it. At this point it can still coexist with
/// a displaced entry, or be rolled back together with its peers on a secondary width.
pub(super) fn record_wide_build(
    rank: usize, key: WideMoeCacheKey, warm: bool, dags: &[PreparedDag], session: &DagSession,
    schedule: &crate::engine::nemochonk::experts::wide::WideMoeSchedule,
) {
    let (slot_rows, waves, live) = schedule.v2.as_ref()
        .map_or((0, 0, 0), |(plan, _, _)| (plan.slot_rows, plan.n_waves, plan.d_exp_live));
    let routed = schedule.has_v2_compact();
    write_stage_stderr_line(&format!(
        "[PROFILE expert_build stage {rank}] warm={warm} block={} T={} class={:?} slot_rows={slot_rows} routed={routed} waves={waves} live={live} dags={} pages={} free={} total={} table_free={} table_extent={}\n",
        key.block_idx, key.sub_rows, key.expert_class, dags.len(),
        dags.iter().map(PreparedDag::command_pages).sum::<usize>(),
        session.free_command_pages(), session.total_command_pages(),
        session.free_compact_table_runs(), session.largest_compact_table_runs(),
    ));
}

/// What a stage holds besides experts and prompt programs while two tile widths are resident: the
/// session, the drafter and the first decode programs.
const BESIDE_RESERVE_PAGES: u64 = POOL_PIN_DECODE_RESERVE_PAGES + 4_096;

/// Whether the prompt programs are prepared before the decode programs. Decode programs take
/// 10,000 to 28,000 pages, which leaves a wide tile without its experts for the first prompt.
pub(super) const fn prompt_first(tiles: &TileOptions, border_rows: u32) -> bool {
    tiles.pool_pin || border_rows > NEMOCHONK_TILE_ROWS
}

/// The context lengths whose programs for tiles of `rows` are ready before the first prompt.
///
/// With one length resident at a time, only those of a prompt of 8K; with a narrow width for the
/// prompts up to 8K, only the length after it.
// TODO(proof #1217): no length twice, none below `rows` unless the context itself is, none above it.
pub(super) fn prepared_lengths(rows: u32, max_len: u32, pool_pin: bool, two_widths: bool) -> Result<Vec<u32>, String> {
    let targets: &[u32] = match rows {
        _ if two_widths => &[32_768],
        0..=2_048 => &[2_048, 8_192, 32_768],
        2_049..=4_096 if pool_pin => &[4_096, 8_192],
        2_049..=4_096 => &[4_096, 8_192, 32_768],
        _ if pool_pin => &[8_192],
        _ => &[8_192, 32_768],
    };
    let mut lengths = Vec::new();
    for &target in targets.iter().filter(|&&t| rows <= t && t <= max_len) {
        let bucket = super::prefill::full_tile_bucket(rows, ctx_bucket_for(u64::from(target), max_len)?, max_len);
        if !lengths.contains(&bucket) {
            lengths.push(bucket);
        }
    }
    if lengths.is_empty() {
        let end = if two_widths { max_len } else { rows };
        lengths.push(ctx_bucket_for(u64::from(end), max_len)?);
    }
    Ok(lengths)
}

/// Whether a load prepares only the few decode programs the pin leaves room for in the common
/// command area: there the rest of the pages belongs to the experts of the prompt. The wide area
/// holds the whole set beside both tile widths (9,799 pages for one user, with 28,100 free).
// TODO(proof #1217): the pin shortens the decode programs of the start only where the
// session has no more than the common pages.
pub(super) const fn decode_set_short(pool_pin: bool, pool: u64) -> bool {
    pool_pin && pool <= POOL_PAGES
}

/// The free pages without which no further decode program is prepared at the start. With the pin
/// the first two, for one token and for a draft, may take half of the decode reserve; the others
/// of a whole set (`short` false) leave what two resident widths were promised.
// TODO(proof #1217): no decode program of the start takes pages below the floor of its load.
pub(super) const fn decode_floor(pool_pin: bool, short: bool, prepared: usize) -> usize {
    if pool_pin && prepared < 2 {
        POOL_PIN_DECODE_RESERVE_PAGES as usize / 2
    } else if pool_pin && !short {
        BESIDE_RESERVE_PAGES as usize
    } else {
        MIN_FREE_CMD_PAGES_FOR_COMPILE
    }
}

/// What becomes of the expert programs of a tile once it ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Keep {
    /// They stay, and push out others when they must.
    Always,
    /// They stay beside those of the full width, and never push one out.
    Beside,
    /// Retain the most recent unmasked read width only while there is spare room.
    LastShort,
    /// They go at once.
    Never,
}

/// Which expert programs of prompt tiles of `rows` stay when only `full` tiles are common.
///
/// `ready` are the programs of the full width; `fits` tells whether both widths have room.
// TODO(proof #1217): a width other than `full` never pushes out the experts of `full`.
pub(super) fn keep_width(rows: u32, full: u32, bucketed: bool, ready: bool, fits: impl FnOnce() -> Result<bool, String>) -> Result<Keep, String> {
    let common = SUPPORTED_PREFILL_TILE_ROWS.contains(&rows) || (bucketed && is_canonical_wide_prefill_rows(rows));
    let own = common && (rows == full || !ready || (bucketed && rows < NEMOCHONK_TILE_ROWS));
    Ok(if own {
        Keep::Always
    } else if ready && fits()? {
        Keep::Beside
    } else {
        Keep::Never
    })
}

/// Whether the experts of a second, narrower tile width stay resident beside those of the full one,
/// with the largest prompt program of any length and [`BESIDE_RESERVE_PAGES`].
// TODO(proof #1217): both widths of experts fit the cache and, with the prompt programs, the pool.
fn both_widths_fit(full: StagePages, narrow: StagePages, both_prompts: bool, [held, blocks, capacity]: [usize; 3], pool: u64) -> bool {
    let prompts = if both_prompts { full.prefill + narrow.prefill } else { full.prefill.max(narrow.prefill) };
    held + blocks <= capacity && full.all_moe + narrow.all_moe + prompts + BESIDE_RESERVE_PAGES <= pool
}

/// The bytes of commands beyond the common ones that a stage asks its session for: those its
/// settings count on (`wanted`, [`TileOptions::wide_commands`]), which only a session on the Reports
/// image of the process's own profile has. The plan of the load counted on them too, so a stage
/// that cannot have them does not open its card.
// TODO(proof #1217): a session is asked for exactly the pages its page rules count, or not opened.
pub(super) fn session_wide(wanted: u64, compact_reports: bool, reader_images: bool) -> Result<u64, String> {
    match (wanted, compact_reports, reader_images) {
        (0, ..) => Ok(0),
        (_, false, _) => Err("a profile with config-wide.json needs a staged G2R1 Reports or SramB MME image".into()),
        (_, _, true) => Err("a profile with config-wide.json cannot be used beside the routed NIC images of a reader".into()),
        (wide, true, false) => Ok(wide),
    }
}

/// Whether a load prepares a second, narrower width at the start at all: with more command pages
/// than the common area has, and not where the short width of several cards is the second one.
const fn narrow_wanted(pool: u64, two_widths: bool) -> bool {
    pool > POOL_PAGES && !two_widths
}

/// The most pages tiles of `rows` take at any context length up to `max_ctx`. Mixers that address
/// the pieces in place can take more at a middle length, where they still fit, than at the longest.
fn largest_pages(
    spec: &NemoChonkSpec,
    blocks: std::ops::Range<usize>,
    rows: u32,
    max_ctx: u64,
    options: PrefillOptions,
) -> Result<StagePages, String> {
    let mut most = StagePages::default();
    for length in [8_192u64, 32_768, 131_072, 262_144, 524_288, 1_048_576] {
        let ctx = length.min(max_ctx).max(u64::from(rows));
        let pages = stage_pages(spec, blocks.clone(), rows, ctx, options)?;
        most.prefill = most.prefill.max(pages.prefill);
        most.one_moe = most.one_moe.max(pages.one_moe);
        most.all_moe = most.all_moe.max(pages.all_moe);
        if length >= max_ctx {
            break;
        }
    }
    Ok(most)
}

/// The pages one prompt program needs, and what is resident already.
#[derive(Clone, Copy, Debug)]
pub(super) struct PoolBudget {
    prefill: usize,
    pub one_moe: usize,
    all_moe: usize,
    wide_resident: usize,
    decode_resident: usize,
}

impl PoolBudget {
    /// The free pages with which the program fits without pushing out an expert or decode program.
    /// `built` are the pages it takes when most of it comes from another one.
    pub(super) fn target_free(&self, built: Option<usize>) -> usize {
        prefill_pool_pin_target_free(
            built.map_or(self.prefill, |b| b.min(self.prefill)),
            self.all_moe,
            self.wide_resident,
            POOL_PIN_DECODE_RESERVE_PAGES as usize,
            self.decode_resident,
        )
    }

    /// An unpriced donor is budgeted as a full build. Give up donor ownership before reclaim.
    // TODO(proof #1217): reclaim for a full build holds no donor pages on behalf of the build.
    pub(super) fn target_for_build<D>(
        &self,
        donor: &mut Option<D>,
        built: Option<usize>,
        free: usize,
        release: impl FnOnce(Option<D>) -> Result<(), String>,
    ) -> Result<usize, String> {
        let target = self.target_free(built);
        if built.is_none() && free < target {
            release(donor.take())?;
        }
        Ok(target)
    }

    /// The free pages with which one more expert block leaves the decode reserve alone.
    pub(super) fn block_floor(&self) -> usize {
        self.one_moe + self.decode_reserve()
    }

    /// Already-resident decode pages count toward the reserve.
    pub(super) fn decode_reserve(&self) -> usize {
        (POOL_PIN_DECODE_RESERVE_PAGES as usize).saturating_sub(self.decode_resident)
    }
}

impl DirectStageBackend {
    fn block_range(&self) -> std::ops::Range<usize> {
        let blocks = &self.arena.blocks;
        blocks.first().map_or(0..0, |first| first.block_idx..first.block_idx + blocks.len())
    }

    /// Prompts up to 8K run in tiles of [`SHORT_TILE_ROWS`], beside those of the full width.
    pub(super) fn two_widths(&self) -> bool {
        self.prefill_options.tiles.two_widths(self.max_wide_sub_rows(), self.arena.world_size)
    }

    // (a tile of the narrow width never reaches beyond 8K)
    pub(super) fn narrow_fits_beside(&self, rows: u32) -> Result<bool, String> {
        self.widths_fit(rows, rows == SHORT_TILE_ROWS)
    }

    /// Whether the experts of tiles of `rows` fit beside those of the full width, with the prompt
    /// programs of both widths (`both_prompts`) or the larger of the two.
    fn widths_fit(&self, rows: u32, both_prompts: bool) -> Result<bool, String> {
        let full = self.max_wide_sub_rows();
        if !self.prefill_options.tiles.pool_pin || ![NEMOCHONK_TILE_ROWS, SHORT_TILE_ROWS].contains(&rows) || full <= rows {
            return Ok(false);
        }
        let max_ctx = (self.arena.lane_state.capacity_len as u64).max(u64::from(full));
        let narrow_ctx = if rows == SHORT_TILE_ROWS { max_ctx.min(8_192) } else { max_ctx };
        let pages = |rows, ctx| largest_pages(&self.spec, self.block_range(), rows, ctx, self.prefill_options);
        let held = self.wide_moe_cache.iter().filter(|(k, _)| k.sub_rows == full && k.expert_class == ExpertClass::Reading).count();
        let entries = [held, self.moe_cfgs.len(), self.wide_moe_cache.capacity()];
        Ok(both_widths_fit(pages(full, max_ctx)?, pages(rows, narrow_ctx)?, both_prompts, entries, self.prefill_options.tiles.pool_pages))
    }

    /// Whether the prompt programs of tiles of 1,024 rows are prepared at the start beside those of
    /// a wider full tile. Short prompts and the rest of long ones run in them. Only a session with
    /// the wide command area does so: in the common one the decode programs need those pages (with
    /// both widths resident, one prompt program left 1,710 pages free).
    // TODO(proof #1217): a second width is prepared only in the wide command area and only
    // where `both_widths_fit` holds for both prompt programs.
    pub(super) fn narrow_prepared(&self) -> Result<bool, String> {
        Ok(narrow_wanted(self.prefill_options.tiles.pool_pages, self.two_widths()) && self.widths_fit(NEMOCHONK_TILE_ROWS, true)?)
    }

    fn width_kept(&self, rows: u32) -> Result<Keep, String> {
        let full = self.max_wide_sub_rows();
        let ready = self.wide_moe_cache.iter().any(|(k, _)| k.sub_rows == full && k.expert_class == ExpertClass::Reading);
        keep_width(rows, full, self.prefill_buckets, ready, || self.narrow_fits_beside(rows))
    }

    /// What becomes of the expert programs of `key`. `one` program at a time needs them to stay.
    pub(super) fn keep_wide(&self, key: &WideMoeCacheKey, one: bool) -> Result<Keep, String> {
        let tiles = self.prefill_options.tiles;
        if self.bypass_decode_cache {
            Ok(Keep::Never)
        } else if one || key.expert_class != ExpertClass::Reading || self.wide_moe_cache.contains(key) {
            Ok(Keep::Always)
        } else if self.prefill_options.resident_tail != 0 && crate::decisions::pc_transient_read(
            u64::from(key.sub_rows), u64::from(self.max_wide_sub_rows()), u64::from(self.prefill_options.resident_tail),
        ) {
            let short = crate::decisions::pc_short_read(
                key.sub_rows.into(), self.max_wide_sub_rows().into(),
                self.prefill_options.resident_tail.into(), GDP_CHUNK_TOKENS.into(),
            );
            Ok(if short { Keep::LastShort } else { Keep::Never })
        } else if !(tiles.pool_pin || tiles.share_lanes) {
            Ok(Keep::Always)
        } else {
            self.width_kept(key.sub_rows)
        }
    }

    /// The pages of the prompt program for `(sub_rows, ctx_bucket)` under
    /// `GAUDIUM_NEMO_PREFILL_POOL_PIN=1`. Experts that do not stay count for one block.
    pub(super) fn stage_prefill_pool_budget(&self, sub_rows: u32, ctx_bucket: u32) -> Result<PoolBudget, String> {
        let pages = stage_pages(&self.spec, self.block_range(), sub_rows, u64::from(ctx_bucket), self.prefill_options)?;
        let (one_moe, all_moe) = (pages.one_moe as usize, pages.all_moe as usize);
        let resident = self
            .wide_moe_cache
            .iter()
            .filter(|(k, _)| k.sub_rows == sub_rows && k.expert_class == ExpertClass::Reading)
            .count();
        let goes = self.prefill_options.tiles.pool_pin && resident == 0 && self.width_kept(sub_rows)? == Keep::Never;
        Ok(PoolBudget {
            prefill: pages.prefill as usize,
            one_moe,
            all_moe: if goes { one_moe } else { all_moe },
            wide_resident: resident.saturating_mul(one_moe).min(all_moe),
            decode_resident: if self.decode_cache.stats().entries >= 2 { POOL_PIN_DECODE_RESERVE_PAGES as usize / 2 } else { 0 },
        })
    }

    /// A resident program to build the one of `key` from, and the pages that then takes if only its
    /// index scans are built. A tile takes from the same tile of its user at another context length;
    /// from other users only a load that shares across them.
    // TODO(proof #1217): programs of another user are offered only as `CrossLane` or as the
    // `others` of `SameUser`, and `own` holds programs of the same user, tile and state slots alone.
    pub(super) fn prefill_donor(&self, key: PrefillProgramKey) -> Result<Option<(PrefillDonor, Option<usize>)>, String> {
        let tiles = self.prefill_options.tiles;
        if self.arena.formats.checked_tiles(self.arena.border_rows) {
            return Ok(None);
        }
        let wanted = PrefillFixedKey::from_program_key(key);
        #[cfg(feature = "rapid-stage")]
        if !self.rapid_prefill_donors.is_empty() || super::rapid::has_active_replacements() {
            // Selective DAG reuse (#1314): offer matching same-user donors as `SameUser` (never
            // `Exact` splice) so every DAG checks its per-DAG fingerprint (including active
            // replacement kernel pins) before reusing any `Arc<PreparedDag>`.
            let own: Vec<_> = self
                .prefill_cache
                .iter()
                .map(|(_, program)| &program.fixed)
                .chain(self.rapid_prefill_donors.iter())
                .filter(|f| f.key == wanted)
                .map(Arc::clone)
                .collect();
            return Ok((!own.is_empty()).then_some((
                PrefillDonor::SameUser { own, others: Vec::new() },
                None,
            )));
        }
        let resident = || self.prefill_cache.iter().map(|(_, program)| &program.fixed);
        // Two context lengths differ in the programs of the sparse mixers alone.
        let (own, others): (Vec<_>, Vec<_>) = resident()
            .filter(|f| f.key.cross_lane() == wanted.cross_lane())
            .map(Arc::clone)
            .partition(|f| f.key == wanted);
        let others = if tiles.share_lanes { others } else { Vec::new() };
        Ok(match (own.is_empty(), others.is_empty()) {
            (true, true) => None,
            (true, false) => Some((PrefillDonor::CrossLane(others), None)),
            (false, _) => Some((PrefillDonor::SameUser { own, others }, None)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::prefill_cache::pool_pages;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};

    #[test]
    fn the_first_prompt_of_8k_finds_its_programs() {
        for rows in [1_024u32, 2_048, 4_096, 8_192] {
            for pin in [false, true] {
                let ready = prepared_lengths(rows, 1_048_576, pin, false).unwrap();
                for end in (rows..=8_192).step_by(rows as usize) {
                    let bucket = ctx_bucket_for(u64::from(end), 1_048_576).unwrap();
                    let bucket = super::super::prefill::full_tile_bucket(rows, bucket, 1_048_576);
                    assert!(ready.contains(&bucket) || rows == 1_024, "{rows} {pin} {end}: {ready:?}");
                }
                assert!(ready.iter().all(|&b| b >= rows) && ready.windows(2).all(|w| w[0] < w[1]));
                assert_eq!(ready.contains(&32_768), !pin || rows <= 2_048);
                assert_eq!(prepared_lengths(rows, rows, pin, false).unwrap(), [ctx_bucket_for(u64::from(rows), rows).unwrap()]);
            }
            assert_eq!(prepared_lengths(rows, 1_048_576, true, true).unwrap(), [32_768]);
            assert_eq!(prepared_lengths(rows, 16_384, true, true).unwrap(), [16_384]);
        }
    }

    #[test]
    fn a_rare_width_never_displaces_the_experts_of_full_tiles() {
        let keep = |rows, full, bucketed, ready, fits| keep_width(rows, full, bucketed, ready, || Ok(fits)).unwrap();
        for ready in [false, true] {
            assert_eq!(keep(8_192, 8_192, false, ready, false), Keep::Always);
            // (tails of a prompt no tile width divides)
            for rows in [3_071, 3_072, 7_168] {
                assert_eq!(keep(rows, 8_192, false, ready, false), Keep::Never);
            }
            assert_eq!(keep(256, 4_096, true, ready, false), Keep::Always);
        }
        assert_eq!(keep(1_024, 4_096, false, false, false), Keep::Always);
        for (fits, kept) in [(false, Keep::Never), (true, Keep::Beside)] {
            assert_eq!(keep(1_024, 4_096, false, true, fits), kept);
            assert_eq!(keep(512, 4_096, false, true, fits), kept);
            assert_eq!(keep(4_096, 8_192, true, true, fits), kept);
        }
    }

    #[test]
    fn two_widths_stay_only_within_the_cache_and_the_pool() {
        let pages = |prefill, all_moe| StagePages { prefill, one_moe: 0, all_moe };
        let rest = POOL_PAGES - BESIDE_RESERVE_PAGES;
        let (full, narrow) = (pages(5_000, 10_000), pages(800, rest - 15_800));
        assert!(both_widths_fit(full, narrow, true, [28, 28, 64], POOL_PAGES));
        assert!(!both_widths_fit(full, pages(801, narrow.all_moe), true, [28, 28, 64], POOL_PAGES));
        assert!(both_widths_fit(full, pages(801, narrow.all_moe), false, [28, 28, 64], POOL_PAGES));
        assert!(!both_widths_fit(full, narrow, true, [40, 28, 64], POOL_PAGES));
        // (the wide command area holds what the common one cannot: a page more, up to all it adds)
        let wide = pool_pages(96 << 20);
        assert_eq!(wide - POOL_PAGES, 24_576);
        assert!(both_widths_fit(full, pages(801, narrow.all_moe), true, [28, 28, 64], wide));
        assert!(both_widths_fit(full, pages(800 + 24_576, narrow.all_moe), true, [28, 28, 64], wide));
        assert!(!both_widths_fit(full, pages(801 + 24_576, narrow.all_moe), true, [28, 28, 64], wide));
        assert!(narrow_wanted(wide, false));
        assert!(!narrow_wanted(POOL_PAGES, false) && !narrow_wanted(wide, true));
        // (a session is asked for the wide area only where it can have it; elsewhere the card stays closed)
        assert_eq!([session_wide(0, false, false), session_wide(0, true, true)], [Ok(0), Ok(0)]);
        assert_eq!(session_wide(96 << 20, true, false), Ok(96 << 20));
        assert!(session_wide(96 << 20, false, false).is_err() && session_wide(96 << 20, true, true).is_err());
        for spec in [flash_spec_for_tests(), nano_spec_for_tests()] {
            for split in [crate::engine::nemochonk::cards::prefill_cache::MixerSplit::Off, crate::engine::nemochonk::cards::prefill_cache::MixerSplit::Loop] {
                let tiles = TileOptions { split, slot_h: 64, pool_pin: true, ..Default::default() };
                let options = PrefillOptions { tiles, ..Default::default() };
                let most = largest_pages(&spec, 0..10, 4_096, 1_048_576, options).unwrap();
                for ctx in [8_192, 32_768, 131_072, 262_144, 524_288, 1_048_576] {
                    let at = stage_pages(&spec, 0..10, 4_096, ctx, options).unwrap();
                    assert!(at.prefill <= most.prefill && at.all_moe <= most.all_moe, "{split:?} {ctx}");
                }
            }
        }
    }

    #[test]
    fn a_full_build_releases_its_donor_before_reclaiming_another_user() {
        // The oldest program alone can supply the missing pages if the donor lets it go.
        let budget = PoolBudget {
            prefill: 100, one_moe: 0, all_moe: 0, wide_resident: 0,
            decode_resident: POOL_PIN_DECODE_RESERVE_PAGES as usize,
        };
        let mut cache = PreparedProgramCache::new(2);
        let own = Arc::new(80usize);
        let mut donor = Some(Arc::clone(&own));
        cache.try_insert_miss(0, own, &[], |_| unreachable!()).unwrap();
        cache.try_insert_miss(1, Arc::new(100), &[], |_| unreachable!()).unwrap();
        let mut free = 20;
        // Preserve sharing when a full build already fits or only the known scan pages are needed.
        assert_eq!(budget.target_for_build(&mut donor, None, 100, |_| unreachable!()), Ok(100));
        assert_eq!(budget.target_for_build(&mut donor, Some(10), free, |_| unreachable!()), Ok(10));
        assert!(donor.is_some());
        let mut detached = vec![Arc::new(20usize)];
        let target = budget.target_for_build(&mut donor, None, free, |local| {
            free += local.and_then(Arc::into_inner).unwrap_or_default();
            free += detached.drain(..).filter_map(Arc::into_inner).sum::<usize>();
            Ok(())
        }).unwrap();
        assert_eq!(free, 40, "unique detached pages are free before cache reclaim");
        assert!(detached.is_empty());
        let check = reclaim_prefill_only_for_pool_pin(
            &mut cache, &SramFlightGuard::new(), &[], |_| false, &mut free, |n| *n, target,
            |n, block| *n += Arc::into_inner(block).unwrap_or_default(),
        ).unwrap();
        assert_eq!((check.evicted_prefill, free), (1, 120));
        assert!(cache.contains(&1) && donor.is_none());
    }

    #[test]
    fn a_pinned_pool_gives_up_its_optional_prompt_programs_before_any_other() {
        // (key: number and whether the program is optional; value: its pages)
        let (masked, optional) = ([(0u32, false), (1, false)], [(2u32, true), (3, true)]);
        for optional_first in [true, false] {
            let mut cache = PreparedProgramCache::new(8);
            let order = if optional_first { [optional, masked] } else { [masked, optional] };
            for key in order.into_iter().flatten() {
                cache.try_insert_miss(key, 50usize, &[], |_| unreachable!()).ok().unwrap();
            }
            let reclaim = |cache: &mut PreparedProgramCache<(u32, bool), usize>, free: &mut usize, target| {
                reclaim_prefill_only_for_pool_pin(
                    cache, &SramFlightGuard::new(), &[], |k: &(u32, bool)| k.1, free, |n| *n, target, |n, pages| *n += pages,
                ).unwrap()
            };
            // One optional program gives the room: the older one goes, every masked one stays.
            let mut free = 10;
            let check = reclaim(&mut cache, &mut free, 60);
            assert_eq!((check.evicted_prefill, check.fits_without_touching_pinned_caches, free), (1, true, 60), "{optional_first}");
            assert!(masked.iter().all(|k| cache.contains(k)) && !cache.contains(&optional[0]) && cache.contains(&optional[1]));
            // More than the optional ones hold: both are gone before the oldest masked one.
            let check = reclaim(&mut cache, &mut free, 150);
            assert_eq!((check.evicted_prefill, check.fits_without_touching_pinned_caches, free), (2, true, 160), "{optional_first}");
            assert!(!cache.contains(&optional[1]) && !cache.contains(&masked[0]) && cache.contains(&masked[1]));
            // The helper alone never releases a masked program, also where the room is not made.
            let mut cache = PreparedProgramCache::new(8);
            for key in order.into_iter().flatten() {
                cache.try_insert_miss(key, 50usize, &[], |_| unreachable!()).ok().unwrap();
            }
            let mut free = 0;
            let made = optional_prefill_room(
                &mut cache, &SramFlightGuard::new(), &[optional[0]], |k: &(u32, bool)| k.1, &mut free, |n| *n >= 500, |n, pages| *n += pages,
            ).unwrap();
            // (a spared optional program stays as well)
            assert_eq!((made, free), (false, 50), "{optional_first}");
            assert!(masked.iter().all(|k| cache.contains(k)) && cache.contains(&optional[0]) && !cache.contains(&optional[1]));
        }
    }

    #[test]
    fn the_first_decode_programs_may_use_half_of_their_reserve() {
        let half = POOL_PIN_DECODE_RESERVE_PAGES as usize / 2;
        assert_eq!([0, 1, 2].map(|n| decode_floor(true, true, n)), [half, half, MIN_FREE_CMD_PAGES_FOR_COMPILE]);
        assert_eq!(decode_floor(false, false, 0), MIN_FREE_CMD_PAGES_FOR_COMPILE);
        // In the wide command area the pin keeps the whole set, down to the reserve of two widths.
        let wide = pool_pages(96 << 20);
        assert_eq!([(true, POOL_PAGES), (true, wide), (false, POOL_PAGES), (false, wide)].map(|(pin, pool)| decode_set_short(pin, pool)), [true, false, false, false]);
        assert_eq!([0, 1, 2, 20].map(|n| decode_floor(true, false, n)), [half, half, BESIDE_RESERVE_PAGES as usize, BESIDE_RESERVE_PAGES as usize]);
        assert!(BESIDE_RESERVE_PAGES as usize > MIN_FREE_CMD_PAGES_FOR_COMPILE);
        let budget = PoolBudget { prefill: 3_000, one_moe: 200, all_moe: 5_600, wide_resident: 5_600, decode_resident: half };
        assert_eq!(budget.target_free(None), 3_000 + half);
        assert_eq!(budget.target_free(Some(500)), 500 + half);
        assert_eq!(budget.target_free(Some(9_000)), 3_000 + half);
        assert_eq!(budget.block_floor(), 200 + half);
    }
}
