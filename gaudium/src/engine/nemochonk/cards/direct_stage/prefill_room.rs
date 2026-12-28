//! Which prompt and wide expert programs a stage prepares at the start, keeps, and builds from one
//! another.
use super::*;
use crate::engine::nemochonk::cards::prefill_cache::{
    direct_offsets, scan_site_pages, stage_pages, MixerSplit, PrefillDonor, PrefillFixedKey, StagePages, TileOptions,
    ZeroEdma, POOL_PAGES, SHORT_TILE_ROWS,
};
use crate::engine::nemochonk::runtime::engine::{NEMOCHONK_TILE_ROWS, SUPPORTED_PREFILL_TILE_ROWS};
use std::sync::Arc;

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
// TODO(rusty-bends-overhaul): no length twice, none below `rows` unless the context itself is, none above it.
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

/// The free pages without which no further decode program is prepared at the start. With the pin
/// the first two, for one token and for a draft, may take half of the decode reserve.
pub(super) const fn decode_floor(pool_pin: bool, prepared: usize) -> usize {
    if pool_pin && prepared < 2 {
        POOL_PIN_DECODE_RESERVE_PAGES as usize / 2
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
    /// They go at once.
    Never,
}

/// Which expert programs of prompt tiles of `rows` stay when only `full` tiles are common.
///
/// `ready` are the programs of the full width; `fits` tells whether both widths have room.
// TODO(rusty-bends-overhaul): a width other than `full` never pushes out the experts of `full`.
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
// TODO(rusty-bends-overhaul): both widths of experts fit the cache and, with the prompt programs, the pool.
fn both_widths_fit(full: StagePages, narrow: StagePages, both_prompts: bool, [held, blocks, capacity]: [usize; 3]) -> bool {
    let prompts = if both_prompts { full.prefill + narrow.prefill } else { full.prefill.max(narrow.prefill) };
    held + blocks <= capacity && full.all_moe + narrow.all_moe + prompts + BESIDE_RESERVE_PAGES <= POOL_PAGES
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

    /// An unpriced donor is budgeted as a full build. If that requires eviction, give up the
    /// borrowed references while all their programs still have a cache owner.
    // TODO(rusty-bends-overhaul): reclaim for a full build holds no donor pages on behalf of the build.
    pub(super) fn target_for_build<D>(&self, donor: &mut Option<D>, built: Option<usize>, free: usize) -> usize {
        let target = self.target_free(built);
        if built.is_none() && free < target {
            *donor = None;
        }
        target
    }

    /// The free pages with which one more expert block leaves the decode reserve alone.
    pub(super) fn block_floor(&self) -> usize {
        self.one_moe + (POOL_PIN_DECODE_RESERVE_PAGES as usize).saturating_sub(self.decode_resident)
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
        let full = self.max_wide_sub_rows();
        if !self.prefill_options.tiles.pool_pin || ![NEMOCHONK_TILE_ROWS, SHORT_TILE_ROWS].contains(&rows) || full <= rows {
            return Ok(false);
        }
        let max_ctx = (self.arena.lane_state.capacity_len as u64).max(u64::from(full));
        let narrow_ctx = if rows == SHORT_TILE_ROWS { max_ctx.min(8_192) } else { max_ctx };
        let pages = |rows, ctx| largest_pages(&self.spec, self.block_range(), rows, ctx, self.prefill_options);
        let held = self.wide_moe_cache.iter().filter(|(k, _)| k.sub_rows == full && k.expert_class == ExpertClass::Reading).count();
        let entries = [held, self.moe_cfgs.len(), self.wide_moe_cache.capacity()];
        Ok(both_widths_fit(pages(full, max_ctx)?, pages(rows, narrow_ctx)?, rows == SHORT_TILE_ROWS, entries))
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
        } else if one || !(tiles.pool_pin || tiles.share_lanes) || key.expert_class != ExpertClass::Reading || self.wide_moe_cache.contains(key) {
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
    // TODO(rusty-bends-overhaul): programs of another user are offered only as `CrossLane` or as the
    // `others` of `SameUser`, and `own` holds programs of the same user, tile and state slots alone.
    pub(super) fn prefill_donor(&self, key: PrefillProgramKey) -> Result<Option<(PrefillDonor, Option<usize>)>, String> {
        let tiles = self.prefill_options.tiles;
        let hoisted = tiles.split.pieces(key.sub_rows).and(match tiles.split {
            MixerSplit::Hoisted(direct) => Some(direct),
            _ => None,
        });
        if self.arena.formats.checked_tiles(self.arena.border_rows) {
            return Ok(None);
        }
        let direct = match hoisted {
            Some(mode) if mode != ZeroEdma::Off => {
                direct_offsets(&self.spec, self.block_range(), key.sub_rows, u64::from(key.ctx_bucket), self.prefill_options)?
            }
            _ => Default::default(),
        };
        let wanted = PrefillFixedKey::from_program_key(key, direct);
        let resident = || self.prefill_cache.iter().map(|(_, program)| &program.fixed);
        if hoisted.is_some() {
            if let Some(same) = resident().find(|f| f.can_splice && f.key == wanted) {
                let pages = same.scan_sites.len() * scan_site_pages(u64::from(key.ctx_bucket))? as usize;
                return Ok(Some((PrefillDonor::Exact(Arc::clone(same)), Some(pages))));
            }
            if let Some(near) = resident().find(|f| f.key.base() == wanted.base()) {
                return Ok(Some((PrefillDonor::CrossTier(Arc::clone(near)), None)));
            }
        }
        // Without hoisting, two context lengths differ in the programs of the sparse mixers alone.
        let (own, others): (Vec<_>, Vec<_>) = resident()
            .filter(|f| f.key.cross_lane() == wanted.cross_lane())
            .map(Arc::clone)
            .partition(|f| hoisted.is_none() && f.key.base() == wanted.base());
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
        assert!(both_widths_fit(full, narrow, true, [28, 28, 64]));
        assert!(!both_widths_fit(full, pages(801, narrow.all_moe), true, [28, 28, 64]));
        assert!(both_widths_fit(full, pages(801, narrow.all_moe), false, [28, 28, 64]));
        assert!(!both_widths_fit(full, narrow, true, [40, 28, 64]));
        for spec in [flash_spec_for_tests(), nano_spec_for_tests()] {
            for split in [MixerSplit::Off, MixerSplit::Loop, MixerSplit::Hoisted(ZeroEdma::Auto), MixerSplit::Hoisted(ZeroEdma::All)] {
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
        assert_eq!(budget.target_for_build(&mut donor, None, 100), 100);
        assert_eq!(budget.target_for_build(&mut donor, Some(10), free), 10);
        assert!(donor.is_some());
        let target = budget.target_for_build(&mut donor, None, free);
        let check = reclaim_prefill_only_for_pool_pin(
            &mut cache, &SramFlightGuard::new(), &[], &mut free, |n| *n, target,
            |n, block| *n += Arc::into_inner(block).unwrap_or_default(),
        ).unwrap();
        assert_eq!((check.evicted_prefill, free), (1, 100));
        assert!(cache.contains(&1) && donor.is_none());
    }

    #[test]
    fn the_first_decode_programs_may_use_half_of_their_reserve() {
        let half = POOL_PIN_DECODE_RESERVE_PAGES as usize / 2;
        assert_eq!([0, 1, 2].map(|n| decode_floor(true, n)), [half, half, MIN_FREE_CMD_PAGES_FOR_COMPILE]);
        assert_eq!(decode_floor(false, 0), MIN_FREE_CMD_PAGES_FOR_COMPILE);
        let budget = PoolBudget { prefill: 3_000, one_moe: 200, all_moe: 5_600, wide_resident: 5_600, decode_resident: half };
        assert_eq!(budget.target_free(None), 3_000 + half);
        assert_eq!(budget.target_free(Some(500)), 500 + half);
        assert_eq!(budget.target_free(Some(9_000)), 3_000 + half);
        assert_eq!(budget.block_floor(), 200 + half);
    }
}
