//! Prompt tiles: the cached prefill programs and the wide expert programs.

use super::*;
use super::prefill_room::{prepared_lengths, Keep};
use super::super::lossless::programs::compile_cached_prefill_program;
use crate::engine::multi_card::program_cache::ensure_idle_for_eviction;

// The packed head runs after the prompt program. Like the compiled head it
// consumes the final live row even when the program rounded up to a wider tile.
// TODO(proof #1217): the row ends at valid_rows * 2 * dim, inside the hidden plane.
fn last_prompt_row(hidden: Span, valid_rows: u32, dim: u64) -> Result<Span, String> {
    let last = valid_rows.checked_sub(1).ok_or("no live prompt rows")?;
    let row = dim.checked_mul(2).filter(|&bytes| bytes > 0).ok_or("invalid hidden width")?;
    let (offset, bytes) = crate::decisions::kv_rows_span(u64::from(last), 1, row, hidden.bytes())?;
    hidden.subspan(offset, bytes).map_err(|e| e.to_string())
}

#[test]
fn packed_prompt_head_reads_only_the_last_live_hidden_row() {
    let dim = 4096;
    let row = 2 * dim;
    let plane = g2cf_exec::arena::Arena::hbm(0x1001_60fa_0000_0000, 64 * row).unwrap().backing();
    for valid in [1, 17, 46, 63, 64] {
        let live = last_prompt_row(plane, valid, dim).unwrap();
        assert_eq!(live.address(), plane.address() + u64::from(valid - 1) * row);
        assert_eq!(live.bytes(), row);
    }
    for (valid, width) in [(0, dim), (65, dim), (1, 0), (1, u64::MAX), (3, u64::MAX / 2)] {
        assert!(last_prompt_row(plane, valid, width).is_err());
    }
}

/// Extra command pages generally kept beyond the compile watermark after the prompt programs of a lane
/// behind the first are built at load: what the automatic tile width leaves for all other programs.
/// The decode, draft and packed programs of the first requests come later and must not displace
/// the experts.
const OTHER_LANE_RESERVE_PAGES: usize = AUTO_CACHE_RESERVE_PAGES as usize;

/// Contiguous Compact MME run-table headroom (`512` runs = one maximum-sized `COMPACT_MAX_RUNS`
/// table) preserved both before and after every optional secondary-width `wide_moe` prewarm entry
/// so on-demand compilation still finds at least one full contiguous table slot.
const SECONDARY_PREWARM_COMPACT_RESERVE_RUNS: usize =
    g2cf_proto::mme_indirect::COMPACT_MAX_RUNS as usize;

/// A demanded tile that may sit beside the primary width already asks for
/// this many spare pages before compilation. It must leave them after binding.
const BESIDE_SPARE_PAGES: usize = 512;

/// Query under the session lock. Staging a kernel or a different live width
/// can cost more than the planning estimate, even at the same tile height.
pub(super) fn secondary_room(session: &DagSession, pages: usize) -> bool {
    crate::decisions::v2_moe_secondary_fits(
        session.free_command_pages() as u64,
        pages as u64,
        session.total_compact_table_runs() as u64,
        session.largest_compact_table_runs() as u64,
        SECONDARY_PREWARM_COMPACT_RESERVE_RUNS as u64,
    )
}

/// While the session is locked, require the real page and contiguous run
/// reserves on both sides of an optional bind. Only a complete width stays.
// TODO(proof #1217): release a rejected bundle exactly once and preserve any release error.
fn admit_secondary_wide_moe_with_reserve<S, P>(
    optional_secondary: bool,
    session: &mut S,
    fits: impl Fn(&S) -> bool,
    prepare: impl FnOnce(&mut S) -> Result<P, String>,
    release_built: impl FnOnce(&mut S, P) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<P, String> {
    if optional_secondary && !fits(session) {
        return Err("low command pages or contiguous Compact runs before secondary wide_moe prewarm".into());
    }
    let built = prepare(session)?;
    if optional_secondary && !fits(session) {
        return Err(undone(
            "secondary wide_moe prewarm would consume reserved command pages or contiguous Compact runs".into(),
            release_built(session, built),
        ));
    }
    Ok(built)
}

/// Rolls back newly inserted entries of an incomplete optional secondary prewarm
/// width, leaving primary-width and pinned entries untouched and propagating any release error via
/// [`Released::behind`].
fn rollback_optional_width<K: Ord + Clone, S, V>(
    cache: &mut PreparedProgramCache<K, V>,
    inserted_keys: &[K],
    flight: &SramFlightGuard,
    session: &mut S,
    mut release_one: impl FnMut(&mut S, V) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), String> {
    if inserted_keys.is_empty() {
        return Ok(());
    }
    ensure_idle_for_eviction(flight)?;
    let gone = Released::default();
    for key in inserted_keys.iter().rev() {
        if let Some(old) = cache.remove_if_unpinned(key) {
            gone.note(release_one(session, old));
        }
    }
    gone.behind(Ok(()))
}

/// Retire older short reads before trying a different width. A pinned entry stays
/// until its owner completes, even when that leaves no space for the new read.
fn release_other_transient_reads<S, V>(
    cache: &mut PreparedProgramCache<WideMoeCacheKey, V>,
    keep_rows: u32,
    full: u32,
    resident_tail: u32,
    flight: &SramFlightGuard,
    session: &mut S,
    release_one: impl FnMut(&mut S, V) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<usize, String> {
    if resident_tail == 0 {
        return Ok(0);
    }
    let stale: Vec<WideMoeCacheKey> = cache
        .iter()
        .map(|(k, _)| *k)
        .filter(|k| {
            k.expert_class == ExpertClass::Reading
                && k.sub_rows != keep_rows
                && crate::decisions::pc_short_read(
                    k.sub_rows.into(), full.into(), resident_tail.into(), GDP_CHUNK_TOKENS.into(),
                )
        })
        .collect();
    let before = cache.stats().entries;
    rollback_optional_width(cache, &stale, flight, session, release_one)?;
    Ok(before - cache.stats().entries)
}

// TODO(proof #1217): leave the compile watermark and the decode reserve
// untouched. Additional lanes also need space for packed and per-lane programs.
fn room_for_full_only(free: usize, lanes: usize) -> bool {
    free >= MIN_FREE_CMD_PAGES_FOR_COMPILE + if lanes == 1 { 4096 } else { OTHER_LANE_RESERVE_PAGES }
}

// TODO(proof #1217): select the unmasked program only for a full physical
// tile and only on a cache hit. Never build the optional variant during a request.
pub(super) fn select_prompt(
    key: PrefillProgramKey,
    valid: u32,
    resident: impl FnOnce(&PrefillProgramKey) -> bool,
) -> PrefillProgramKey {
    let exact = PrefillProgramKey { full_only: true, ..key };
    if valid == key.sub_rows && resident(&exact) { exact } else { key }
}

#[test]
fn masked_prefill_uses_an_optional_program_only_for_resident_full_tiles() {
    let key = PrefillProgramKey {
        full_only: false,
        lane: 0,
        sub_rows: 1024,
        border_row_offset: 0,
        ctx_bucket: 8192,
        state_parity: 0,
        conv_slot_in: 0,
        want_all_hidden: true,
        want_last_row_head: true,
        expert_class: ExpertClass::Reading,
    };
    for short in [17, 1009, 1013, 1023] {
        assert_eq!(select_prompt(key, short, |_| unreachable!()), key);
    }
    assert_eq!(select_prompt(key, 1024, |_| false), key);
    assert!(select_prompt(key, 1024, |k| k.full_only).full_only);
    for (users, extra) in [(1, 4096), (2, OTHER_LANE_RESERVE_PAGES)] {
        let reserve = MIN_FREE_CMD_PAGES_FOR_COMPILE + extra;
        assert!(room_for_full_only(reserve, users));
        assert!(!room_for_full_only(reserve - 1, users));
    }
}

// Once the steady decode programs are resident, count the compile watermark
// inside the reserve. The first request still binds MTP and new context keys.
// TODO(proof #1217): leave at least the compile watermark plus 1,024 pages for new keys.
pub(super) fn masked_reserve() -> usize {
    OTHER_LANE_RESERVE_PAGES.max(MIN_FREE_CMD_PAGES_FOR_COMPILE + 1_024)
}

fn masked_pair_fits(free: usize) -> bool {
    free >= masked_reserve()
}

#[test]
fn masked_prefill_two_lanes_keep_room_for_decode() {
    let after_experts = 21_511 - 3_991 - 4_536;
    assert!(masked_pair_fits(after_experts - 3_991));
    assert!(!room_for_full_only(after_experts - 3_991, 2));
    let after_second_lane = 18_200 - 2 * 3_991 - 4_536 - 2 * 128;
    assert!(masked_pair_fits(after_second_lane));
    assert!(!masked_pair_fits(MIN_FREE_CMD_PAGES_FOR_COMPILE + 1_023));
}

#[test]
fn partial_steps_leave_room_for_the_first_request() {
    // Free after the two prompt widths, followed by T=3 and T=2 at 32K.
    let free = 6_125 - 458 - 401;
    let reserve = masked_reserve();
    assert!(free >= reserve);
    assert!(reserve >= MIN_FREE_CMD_PAGES_FOR_COMPILE + 1_024);
    assert!(free - 458 - 401 < reserve);
}

/// Whether the prompt programs of `lane` for one context length are built at load, with `free`
/// command pages left. `floor` is what a build of the first lane asks for, `cost` what that build
/// took for the same context length: a later lane has the same programs on other state, also where
/// it takes most of them from its own shorter context length.
// TODO(proof #1217): a lane behind the first builds only at a known cost, and only if
// OTHER_LANE_RESERVE_PAGES beyond the compile watermark stay free after it.
fn prewarm_fits(lane: usize, free: usize, floor: usize, cost: Option<usize>) -> bool {
    match (lane, cost) {
        (0, _) => free >= floor,
        (_, Some(cost)) => {
            free >= floor && free.saturating_sub(cost) >= MIN_FREE_CMD_PAGES_FOR_COMPILE + OTHER_LANE_RESERVE_PAGES
        }
        (_, None) => false,
    }
}

/// Builds with `donor` once. If that fails the donor goes back through `release` at once, so that
/// whatever is evicted next to make room frees all its pages, and the next attempt builds alone.
// TODO(proof #1217): no donor outlives a failed attempt, and each donated program is
// released once, by its last holder.
fn one_attempt<S, D, P, E>(
    donor: &mut Option<D>,
    session: &mut S,
    build: impl FnOnce(&mut S, Option<&D>) -> Result<P, E>,
    release: impl FnOnce(Option<D>, &mut S),
) -> Result<P, E> {
    let built = build(session, donor.as_ref());
    if built.is_err() {
        release(donor.take(), session);
    }
    built
}

#[cfg(feature = "rapid-stage")]
pub(super) fn release_detached_donors(
    donors: &mut Vec<Arc<CachedPrefillFixed>>,
    session: &mut DagSession,
) -> Result<(), Box<dyn std::error::Error>> {
    let gone = Released::default();
    for donor in donors.drain(..) {
        gone.note(release_fixed_if_unique(donor, session));
    }
    gone.ended()
}

#[test]
fn a_failed_attempt_gives_its_donor_back_before_room_is_made() {
    use std::sync::Arc;
    // A program is a counted page block; the pool gets it back when its last holder lets go.
    fn let_go(held: Option<Vec<Arc<usize>>>, free: &mut usize) {
        held.into_iter().flatten().filter_map(Arc::into_inner).for_each(|pages| *free += pages);
    }
    let (shared, sparse_a, sparse_b) = (Arc::new(3_000usize), Arc::new(700usize), Arc::new(700usize));
    // Two context lengths of one lane: equal programs are one block, held twice.
    let entry_a = vec![Arc::clone(&shared), sparse_a];
    let entry_b = vec![shared, sparse_b];
    let mut free = 0usize;

    // The build fails for lack of pages: the donor is gone before the caller evicts.
    let mut donor = Some(entry_a.clone());
    let failed: Result<(), ()> = one_attempt(&mut donor, &mut free, |_, d| d.map(|_| ()).ok_or(()).and(Err(())), let_go);
    assert!(failed.is_err() && donor.is_none() && free == 0);
    // Evicting one entry frees what it holds alone, the other one the rest, each block once.
    let_go(Some(entry_a), &mut free);
    assert_eq!(free, 700);
    // The second attempt has no donor and builds alone.
    let alone: Result<bool, ()> = one_attempt(&mut donor, &mut free, |_, d| Ok(d.is_none()), let_go);
    assert_eq!(alone, Ok(true));
    let_go(Some(entry_b), &mut free);
    assert_eq!(free, 4_400);

    // A build that succeeds keeps its donor for the caller to release.
    let mut donor = Some(vec![Arc::new(1usize)]);
    let done: Result<usize, ()> = one_attempt(&mut donor, &mut free, |_, d| Ok(d.map_or(0, Vec::len)), let_go);
    assert_eq!((done, donor.is_some(), free), (Ok(1), true, 4_400));
}

#[test]
fn a_later_lane_is_prepared_only_with_room_to_spare() {
    let (floor, keep) = (MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096, MIN_FREE_CMD_PAGES_FOR_COMPILE + OTHER_LANE_RESERVE_PAGES);
    assert!(prewarm_fits(0, floor, floor, None) && !prewarm_fits(0, floor - 1, floor, Some(0)));
    for lane in 1..4 {
        assert!(!prewarm_fits(lane, usize::MAX, floor, None));
        for cost in [0, 700, 3_694] {
            assert!(prewarm_fits(lane, keep + cost, floor, Some(cost)) || keep + cost < floor);
            assert!(!prewarm_fits(lane, keep + cost - 1, floor, Some(cost)));
            assert!(!prewarm_fits(lane, floor - 1, floor, Some(cost)));
        }
    }
    // Two users of 12K each, as measured: 21,511 pages free, 3,694 a tile, 4,536 the experts.
    let free = 21_511 - 3_694 - 4_536;
    assert!(prewarm_fits(1, free, floor, Some(3_694)));
}

// Share the first full tile's program with the next three. Two distinct large
// programs plus their expert programs can force eviction during prewarm.
// TODO(proof #1217): enlarge only the scan bound, never the live cursor, and stay within capacity.
pub(super) fn full_tile_bucket(rows: u32, bucket: u32, capacity: u32) -> u32 {
    if rows == 2_048 && bucket == 2_048 && capacity >= 8_192 {
        8_192
    } else {
        bucket
    }
}

#[test]
fn first_four_extended_tiles_share_a_warm_program() {
    for end in [2048, 4096, 6144, 8192] {
        let bucket = ctx_bucket_for(end, 131_072).unwrap();
        assert_eq!(full_tile_bucket(2048, bucket, 131_072), 8192);
    }
    assert_eq!(full_tile_bucket(2048, 2048, 4096), 2048);
    assert_eq!(full_tile_bucket(1024, 2048, 131_072), 2048);
    assert_eq!(full_tile_bucket(2048, 32768, 131_072), 32768);
}

impl DirectStageBackend {
    /// Active maximum rows per wide prefill segment for this stage (`arena.border_rows`,
    /// clamped to `1..=V2_MAX_WIDE_MOE_ROWS`: `1,024` default, or `2,048` to `8,192` opt-in).
    pub(super) fn max_wide_sub_rows(&self) -> u32 {
        self.arena.border_rows.clamp(1, V2_MAX_WIDE_MOE_ROWS)
    }

    /// This load runs its prompt tiles as the admission checked them (see [`StageFormats::checked_tiles`]).
    pub(super) fn checked_tiles(&self) -> bool {
        self.arena.formats.checked_tiles(self.arena.border_rows)
    }

    /// Copies every non-zero GDP conv ring slot back to slot `0` via one on-card EDMA DAG so
    /// wide cached prefill segments (`prefill_cache`) always look up `conv_slot_in = 0` under
    /// `GAUDIUM_NEMO_PREFILL_BUCKETS=1`. No-op when all conv slots are already `0`.
    // TODO(proof #1217): for every GDP block with `cur != 0`, `conv_slot(cur)` and
    // `conv_slot(0)` are disjoint equal-size FP32 spans; copying them preserves bit-exact conv
    // state while keeping `PrefillProgramKey::conv_slot_in == 0`.
    pub(super) fn normalize_conv_slots_to_zero(&mut self, lane: usize) -> Result<(), String> {
        if self.lane_states[lane].conv_slot.iter().all(|&c| c == 0) {
            return Ok(());
        }
        let bound_lane = self.bound_lane(lane)?;
        let mut nodes = Vec::new();
        for (gdp_idx, &cur) in self.lane_states[lane].conv_slot.iter().enumerate() {
            if cur == 0 {
                continue;
            }
            let bg = bound_lane.gdp[gdp_idx];
            if bg.conv_side() == 0 {
                continue;
            }
            let src = bg.conv_slot(cur).map_err(|e| e.to_string())?;
            let dst = bg.conv_slot(0).map_err(|e| e.to_string())?;
            let bytes = u32::try_from(src.bytes())
                .map_err(|_| "normalize_conv_slots_to_zero byte overflow")?;
            let edma = EdmaTransfer::linear(src, dst, bytes, Element::F32)
                .map_err(|e| format!("normalize_conv_slots_to_zero EDMA: {e:?}"))?;
            nodes.push(Node { op: Operation::Edma(edma), after: vec![] });
        }
        if !nodes.is_empty() {
            self.run_edma_dag(|| Ok(nodes))?;
        }
        self.lane_states[lane].conv_slot.fill(0);
        Ok(())
    }

    /// Pre-compiles one wide prefill width `sub_rows` across `buckets` into `prefill_cache` for every
    /// lane, warming `wide_moe_cache` once for `sub_rows` (shared across all lanes and context buckets).
    /// Each context length goes to all lanes before the next one, and a lane after the first builds
    /// while the reserve for decode stays free (see [`masked_pair_fits`] for two warm lanes).
    /// A `beside` width comes after the full one: it leaves room for the decode programs, which are
    /// prepared last then, and its experts only stay when those of both widths fit.
    /// Returns `(compiled_entries, wide_moe_warmed, hit_budget_limit)`.
    fn prewarm_wide_prefill_width(
        &mut self,
        sub_rows: u32,
        buckets: &[u32],
        beside: bool,
    ) -> Result<(usize, bool, bool), String> {
        self.prewarm_prompt_width(sub_rows, buckets, beside, false)
    }

    fn prewarm_prompt_width(
        &mut self,
        sub_rows: u32,
        buckets: &[u32],
        beside: bool,
        full_only: bool,
    ) -> Result<(usize, bool, bool), String> {
        let base = self.arena_base()?;
        let sram_arena = self.sram_arena().ok();
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;
        let use_wide_moe = self.routes.is_some();
        let (want_last_row_head, want_all_hidden) =
            tile_outputs(is_last_stage, self.arena.mtp.is_some());
        let mut compiled_count = 0usize;
        let mut wide_moe_warmed = false;
        let mut budget_stopped = false;

        let lanes = self.lane_states.len();
        let masked_pair = lanes == 2 && self.prefill_options.mask_tail && !full_only
            && sub_rows == PREFILL_MIXER_CHUNK_ROWS && !self.prefill_pool_pin
            && !self.checked_tiles() && !beside && self.decode_cache.stats().entries > 0;
        let users = buckets.iter().flat_map(|&b| (0..lanes).map(move |lane| (b, lane)));
        // What the first lane took for each context length, and the lanes that went without one.
        let mut costs: BTreeMap<u32, usize> = BTreeMap::new();
        let mut behind: BTreeSet<usize> = BTreeSet::new();
        'outer: for (ctx_bucket, lane) in users {
            if self.prefill_cache.stats().entries >= self.prefill_cache.capacity() {
                budget_stopped = true;
                break;
            }
            let bound_lane = self.bound_lane(lane)?;
            let key = PrefillProgramKey {
                full_only,
                lane,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: want_all_hidden || (want_last_row_head && self.arena.formats.lbf16_head),
                want_last_row_head: want_last_row_head && !self.arena.formats.lbf16_head,
                expert_class: ExpertClass::Reading,
            };
            // A second program is only useful beside a resident masked one.
            if full_only && !self.prefill_cache.contains(&PrefillProgramKey { full_only: false, ..key }) {
                continue;
            }
            if !self.prefill_cache.contains(&key) {
                let min_free = if self.prefill_pool_pin {
                    self.stage_prefill_pool_budget(sub_rows, ctx_bucket)?.target_free(None)
                } else {
                    MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096
                } + if beside { 4096 } else { 0 };
                // (a lane that lacks a shorter context length would build everything, at another cost)
                if behind.contains(&lane) {
                    continue;
                }
                // (what this user or another one already holds is not built again)
                let donor = self.prefill_donor(key)?.map(|(donor, _)| donor);
                let compiled = {
                    let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    let live = guard
                        .as_mut()
                        .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                    let free_before = live.session.free_command_pages();
                    let cost = costs.get(&ctx_bucket).copied();
                    let fits = if masked_pair {
                        match (lane, cost) {
                            (0, _) => masked_pair_fits(free_before),
                            (_, Some(pages)) => masked_pair_fits(free_before.saturating_sub(pages)),
                            (_, None) => false,
                        }
                    } else {
                        prewarm_fits(lane, free_before, min_free, cost)
                    };
                    if !fits || (full_only && !room_for_full_only(free_before, lanes)) {
                        if let Some(donor) = donor {
                            settled(Ok(()), donor.release_if_unique(&mut live.session), Ok)?;
                        }
                        // (a later lane goes without; the first lane of the next length may still fit)
                        if lane > 0 {
                            behind.insert(lane);
                            continue;
                        }
                        budget_stopped = true;
                        break 'outer;
                    }
                    let built = compile_cached_prefill_program(
                        &mut live.session,
                        &mut self.bank,
                        &self.spec,
                        &self.arena,
                        base,
                        sram_arena,
                        &bound_lane,
                        self.gdp_geom,
                        self.dsa_geom,
                        &self.dense_cfgs,
                        &self.moe_cfgs,
                        &self.gdp_index_of_block,
                        &self.sparse_index_of_block,
                        key,
                        use_wide_moe,
                        self.prefill_options,
                        self.stage_order,
                        donor.as_ref(),
                    );
                    let returned = donor.map_or(Ok(()), |donor| donor.release_if_unique(&mut live.session));
                    let built = settled(built, returned, |p| p.map_or(Ok(()), |p| p.release(&mut live.session)));
                    let Some(built) = built.transpose() else { continue };
                    let took = free_before.saturating_sub(live.session.free_command_pages());
                    // Optional programs never reclaim space or displace a mandatory width.
                    let remaining = live.session.free_command_pages();
                    if built.is_ok() && ((full_only && !room_for_full_only(remaining, lanes))
                        || (masked_pair && !masked_pair_fits(remaining)))
                    {
                        if let Ok(p) = built {
                            settled(Ok(()), p.release(&mut live.session), Ok)?;
                        }
                        budget_stopped = true;
                        break 'outer;
                    }
                    if lane == 0 && built.is_ok() {
                        costs.insert(ctx_bucket, took);
                    }
                    if self.profile_enabled {
                        write_stage_stderr_line(&format!(
                            "[PROFILE prewarm_prefill stage {}] lane={lane} T={sub_rows} ctx_bucket={ctx_bucket} built={} cmd_pages={took} free_pages={} full_only={full_only}\n",
                            self.arena.rank,
                            built.is_ok(),
                            live.session.free_command_pages(),
                        ));
                    }
                    match built {
                        Ok(p) => p,
                        Err(e) => match PrepareError::released(e) {
                            PrepareError::Full(_) => {
                                budget_stopped = true;
                                break 'outer;
                            }
                            other => return Err(other.message()),
                        },
                    }
                };
                let wide_specs: Vec<_> = if !full_only && !wide_moe_warmed && (!beside || self.narrow_fits_beside(sub_rows)?) {
                    compiled
                        .steps
                        .iter()
                        .filter_map(|st| match st {
                            CachedPrefillStep::WideMoe(wm) => Some(*wm),
                            CachedPrefillStep::Prepared(_) | CachedPrefillStep::SplitLoop(_) => None,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                {
                    let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    let live = guard
                        .as_mut()
                        .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                    let gone = Released::default();
                    let kept = self
                        .prefill_cache
                        .try_insert_miss(key, compiled, &[], |old| gone.note(old.release(&mut live.session)))
                        .map(drop);
                    inserted("prewarm prefill_cache", kept, &gone, |p| p.release(&mut live.session))?;
                }
                compiled_count += 1;

                // Warm lane- & ctx_bucket-independent `wide_moe_cache` ONCE for `sub_rows` (serves
                // every bucket 2K..1M and every lane without duplicating command pages!).
                // Optional secondary widths (`sub_rows < max_wide_sub_rows()`) enforce post-admission
                // command pages and Compact-table headroom, rolling back the incomplete
                // optional width if any block drops below the reserve or runs out of budget.
                if !wide_specs.is_empty() {
                    let optional_secondary = sub_rows < self.max_wide_sub_rows();
                    let mut newly_warmed: Vec<(WideMoeCacheKey, Option<V2MoeProgramKind>)> =
                        Vec::with_capacity(wide_specs.len());
                    let mut ok_all = true;
                    for wm in wide_specs {
                        let blk = &self.arena.blocks[wm.stage_block_idx];
                        let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) = (&blk.ffn_slice, &blk.ffn)
                        else {
                            continue;
                        };
                        let mp_clone = mp.clone();
                        let fsl_copy = *fsl;
                        match self.prewarm_wide_moe_entry_with_reserve(
                            wm.block_idx,
                            &mp_clone,
                            fsl_copy,
                            sub_rows,
                            ExpertClass::Reading,
                            wm.r_block_in,
                            wm.r_post_mixer,
                            wm.r_out,
                            wm.work_base,
                        ) {
                            Ok(Some(entry)) if optional_secondary => newly_warmed.push(entry),
                            Ok(Some(entry)) => self.record_warmed_moe(entry),
                            Ok(None) => {}
                            Err(e) => {
                                // (optional, but nothing goes on behind a program that could not be released)
                                if left_something(&e) {
                                    return Err(e);
                                }
                                if optional_secondary && !newly_warmed.is_empty() {
                                    let keys: Vec<_> =
                                        newly_warmed.iter().map(|&(k, _)| k).collect();
                                    let mut guard = self
                                        .shared
                                        .lock()
                                        .map_err(|_| "SharedCardSession poisoned")?;
                                    let live = guard.as_mut().ok_or_else(|| {
                                        "DirectStageBackend already closed".to_string()
                                    })?;
                                    rollback_optional_width(
                                        &mut self.wide_moe_cache,
                                        &keys,
                                        &live.sram_guard,
                                        &mut live.session,
                                        |s, old| release(s, old),
                                    )?;
                                    self.wide_moe_v2_kinds
                                        .retain(|k, _| self.wide_moe_cache.contains(k));
                                    if let Some(cap) = self.served_route_capture.as_mut() {
                                        cap.retain_keys(|k| self.wide_moe_cache.contains(k));
                                    }
                                }
                                ok_all = false;
                                budget_stopped = true;
                                break;
                            }
                        }
                    }
                    if ok_all && optional_secondary {
                        for entry in newly_warmed {
                            self.record_warmed_moe(entry);
                        }
                    }
                    if !ok_all && self.prefill_options.resident_tail != 0 && optional_secondary {
                        // This secondary width has one prompt program. Its experts
                        // did not fit, so release that program as well.
                        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                        let live = guard.as_mut().ok_or("DirectStageBackend already closed")?;
                        rollback_optional_width(
                            &mut self.prefill_cache, &[key], &live.sram_guard,
                            &mut live.session, |s, p| p.release(s),
                        )?;
                        compiled_count -= 1;
                    }
                    wide_moe_warmed = ok_all;
                }
            }
        }
        Ok((compiled_count, wide_moe_warmed, budget_stopped))
    }

    /// Pre-compiles canonical short `ExpertClass::Reading` tail widths (`1, 4, 16`) in tile memory
    /// into `decode_cache` while keeping `MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096` free pages.
    fn prewarm_short_reading_buckets(&mut self, max_len: u32) -> Result<usize, String> {
        let base = self.arena_base()?;
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;
        let bound_lane = self.bound_lane(0)?;
        let mut buckets: Vec<u32> = Vec::new();
        for &target in &[2_048u32, 8_192, 512] {
            if target > max_len && !buckets.is_empty() {
                continue;
            }
            let b = step_ctx_bucket(
                u64::from(target.min(max_len)),
                max_len,
                self.dsa_geom.even_batches,
            )?;
            if !buckets.contains(&b) {
                buckets.push(b);
            }
        }
        let mut compiled = 0usize;
        'outer: for &ctx_bucket in &buckets {
            for &sub_rows in CANONICAL_SHORT_PREFILL_BUCKETS.iter().rev() {
                if sub_rows > self.arena.border_rows
                    || sub_rows > max_len
                    || ((self.checked_tiles() || self.arena.formats.lbf16_head)
                        && sub_rows > 8)
                {
                    continue;
                }
                if self.decode_cache.stats().entries >= self.decode_cache.capacity() {
                    break 'outer;
                }
                let key = DecodeProgramKey {
                    lane: 0,
                    sub_rows,
                    border_row_offset: 0,
                    ctx_bucket,
                    want_all_logits: is_last_stage,
                    expert_class: ExpertClass::Reading,
                };
                if self.decode_cache.contains(&key) {
                    continue;
                }
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                if live.session.free_command_pages() < MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096 {
                    break 'outer;
                }
                let prog = match compile_unified_stage_writing(
                    &mut live.session,
                    Admission::Conservative,
                    &mut self.bank,
                    self.routes.as_mut(),
                    self.v2_dispatch.ordinary,
                    Some(live.sram_base),
                    &self.moe_scales_normal,
                    &self.moe_v2_plans,
                    &self.spec,
                    &self.arena,
                    base,
                    &bound_lane,
                    self.gdp_geom,
                    self.dsa_geom,
                    &self.dense_cfgs,
                    &self.moe_cfgs,
                    &self.gdp_index_of_block,
                    &self.sparse_index_of_block,
                    key,
                    self.stage_order,
                    self.bf16_join,
                ) {
                    Ok(p) => p,
                    Err(PrepareError::Full(_)) => break 'outer,
                    Err(e) => return Err(e.message()),
                };
                let v2_counts = prog.v2_moe_counts;
                let gone = Released::default();
                let kept = self
                    .decode_cache
                    .try_insert_miss(key, prog, &[], |old| gone.note(old.release(&mut live.session)))
                    .map(drop);
                inserted("prewarm short-reading decode_cache", kept, &gone, |p| p.release(&mut live.session))?;
                self.v2_moe_selection.of_mut(key.expert_class).note_compiled_counts(v2_counts);
                compiled += 1;
            }
        }
        Ok(compiled)
    }

    /// Pre-compiles the full-width (`1,024`, or opt-in `2,048` / `4,096`) wide-prefill stage
    /// programs + shared `wide_moe_cache` entries at load time (parallel across all N cards) for
    /// common prompt buckets so even the very first prompt pays `0.00 ms` prepare.
    ///
    /// When `GAUDIUM_NEMO_PREFILL_BUCKETS=1` is enabled, also prewarms key canonical partial-tail
    /// buckets (`1, 4, 16` in `decode_cache` and `512, 256, 128, 64, 32` in `prefill_cache` +
    /// `wide_moe_cache`), prioritizing `8K` (warming all 5 `wide_moe_cache` widths for `0..1M`)
    /// before `2K` while keeping at least `MIN_FREE_CMD_PAGES_FOR_COMPILE + 4096` free pages.
    pub fn prewarm_hot_prefill_programs(&mut self) -> Result<usize, String> {
        let t0 = Instant::now();
        let sub_rows = self.max_wide_sub_rows();
        let max_len = self.arena.lane_state.capacity_len as u32;
        if sub_rows < 64 || !sub_rows.is_multiple_of(GDP_CHUNK_TOKENS) || max_len < sub_rows {
            return Ok(0);
        }

        let two_widths = self.two_widths();
        let buckets = prepared_lengths(sub_rows, max_len, self.prefill_pool_pin, two_widths)?;
        let (mut compiled_count, wide_moe_warmed, _) =
            self.prewarm_wide_prefill_width(sub_rows, &buckets, false)?;
        let (mut short, mut short_moe) = (0, false);
        let mut narrow = None;
        if two_widths {
            let rows = SHORT_TILE_ROWS;
            let bucket = ctx_bucket_for(u64::from(max_len.clamp(rows, 8_192)), max_len)?;
            (short, short_moe, _) = self.prewarm_wide_prefill_width(rows, &[bucket], true)?;
            compiled_count += short;
        } else if self.narrow_prepared()? {
            // (short prompts and the rest of long ones; a further context length takes few pages)
            let rows = crate::engine::nemochonk::runtime::engine::NEMOCHONK_TILE_ROWS;
            let lengths = prepared_lengths(rows, max_len, false, false)?;
            (short, short_moe, _) = self.prewarm_wide_prefill_width(rows, &lengths, true)?;
            compiled_count += short;
            narrow = Some((rows, lengths));
        }

        let mut tail_short = 0usize;
        let mut tail_wide = 0usize;
        if self.prefill_buckets && !self.prefill_options.mask_tail {
            tail_short = self.prewarm_short_reading_buckets(max_len)?;
            compiled_count += tail_short;
            // Warm `8K` across all canonical tail widths first so `wide_moe_cache` is populated
            // for every width `512..=32` (serving `0..1M`), then `2K` while page headroom permits.
            let mut tail_targets: Vec<u32> = Vec::new();
            for &target in &[8_192u32, 2_048] {
                if target > max_len && !tail_targets.is_empty() {
                    continue;
                }
                let b = ctx_bucket_for(u64::from(target.min(max_len)), max_len)?;
                if !tail_targets.contains(&b) {
                    tail_targets.push(b);
                }
            }
            'tail_ctx: for &ctx_bucket in &tail_targets {
                for &w in &CANONICAL_WIDE_PREFILL_BUCKETS {
                    if w >= sub_rows || w > ctx_bucket || w > max_len {
                        continue;
                    }
                    let (cnt, _, stopped) = self.prewarm_wide_prefill_width(w, &[ctx_bucket], false)?;
                    tail_wide += cnt;
                    compiled_count += cnt;
                    if stopped {
                        break 'tail_ctx;
                    }
                }
            }
        }
        // Try the cheaper path for aligned tiles last. It shares the masked program's
        // experts. A small pool, a missing entry or a later eviction leaves masking in use.
        if self.prefill_options.mask_tail && sub_rows == PREFILL_MIXER_CHUNK_ROWS
            && !two_widths && !self.prefill_pool_pin && !self.checked_tiles()
        {
            compiled_count += self.prewarm_prompt_width(sub_rows, &buckets, false, true)?.0;
        }
        // A second width is optional. Require its complete expert set to
        // survive the existing command-page and run-table checks.
        if !wide_moe_warmed {
            self.prefill_options.resident_tail = 0;
        } else if self.prefill_options.resident_tail != 0 {
            if let Some(&bucket) = buckets.last() {
                let (count, experts, _) = self.prewarm_wide_prefill_width(FILE_TAIL_ROWS, &[bucket], false)?;
                tail_wide += count;
                compiled_count += count;
                if count > 0 && experts {
                    self.prefill_options.resident_tail = FILE_TAIL_ROWS;
                }
            }
        }
        // Beside a wider full tile the resident narrow width reads short prompts and the rest of
        // long ones. Its whole tiles get the same optional program, where the pool can spare it.
        // TODO(proof #1217): the optional program of the narrow width is built only
        // beside its resident masked one and never displaces a program.
        if let Some((rows, lengths)) = narrow.filter(|_| self.prefill_options.mask_tail && !self.checked_tiles()) {
            compiled_count += self.prewarm_prompt_width(rows, &lengths, true, true)?.0;
        }
        if self.profile_enabled && compiled_count > 0 {
            write_stage_stderr_line(&format!(
                "[PROFILE prewarm_prefill stage {}] warmed {} entries (T={} wide_moe={} short={short} short_moe={short_moe} tail_wide={} tail_short={}) in {:.1}ms\n",
                self.arena.rank,
                compiled_count,
                sub_rows,
                wide_moe_warmed,
                tail_wide,
                tail_short,
                t0.elapsed().as_secs_f64() * 1e3,
            ));
        }
        Ok(compiled_count)
    }

    /// Compiles one `wide_moe_cache` entry without executing it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prewarm_wide_moe_entry(
        &mut self,
        block_idx: usize,
        mp: &MoeWeightsPlan,
        ffn_slice: SpanSlice,
        sub_rows: u32,
        expert_class: ExpertClass,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        work_base: Span,
    ) -> Result<(), String> {
        // Prepare-ahead commits one entry at a time. The bulk prewarmer instead defers
        // accounting until the entire optional width succeeds and can no longer roll back.
        if let Some(entry) = self.prewarm_wide_moe_entry_with_reserve(
            block_idx, mp, ffn_slice, sub_rows, expert_class,
            r_block_in, r_post_mixer, r_out, work_base,
        )? {
            self.record_warmed_moe(entry);
        }
        Ok(())
    }

    fn record_warmed_moe(&mut self, (key, kind): (WideMoeCacheKey, Option<V2MoeProgramKind>)) {
        if let Some(kind) = kind {
            self.wide_moe_v2_kinds.insert(key, kind);
            self.v2_moe_selection.of_mut(key.expert_class).note_compiled(kind, 1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prewarm_wide_moe_entry_with_reserve(
        &mut self,
        block_idx: usize,
        mp: &MoeWeightsPlan,
        ffn_slice: SpanSlice,
        sub_rows: u32,
        expert_class: ExpertClass,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        work_base: Span,
    ) -> Result<Option<(WideMoeCacheKey, Option<V2MoeProgramKind>)>, String> {
        // Both speculative callers must preserve the page and Compact run reserves.
        // Determine that here so neither caller can exempt a secondary width.
        let optional_secondary = sub_rows < self.max_wide_sub_rows();
        let key = wide_moe_key(
            block_idx, sub_rows, expert_class, [r_block_in, r_post_mixer, r_out, work_base],
        );
        if self.wide_moe_cache.contains(&key) {
            return Ok(None);
        }
        if optional_secondary
            && self.wide_moe_cache.stats().entries >= self.wide_moe_cache.capacity()
        {
            return Err("wide_moe_cache at capacity before secondary wide_moe prewarm".into());
        }
        let base = self.arena_base()?;
        let m_cfg = self.moe_cfgs[&block_idx].clone();
        let block_span = ffn_slice.bind(base)?;
        let (mw, v2_spans) = if let Some(v2p) = self.moe_v2_plans.get(&block_idx) {
            let (mw, v2s) = v2p.bind(block_span)?;
            (mw, Some(v2s))
        } else {
            (mp.bind(block_span)?, None)
        };
        let scales_normal = self
            .moe_scales_normal
            .get(&block_idx)
            .copied()
            .unwrap_or([false, false]);
        let (floor, reserve) = if self.prefill_pool_pin {
            let budget = self.stage_prefill_pool_budget(sub_rows, sub_rows)?;
            (budget.block_floor(), budget.decode_reserve())
        } else {
            (MIN_FREE_CMD_PAGES_FOR_COMPILE + 2048, MIN_FREE_CMD_PAGES_FOR_COMPILE)
        };
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        if live.session.free_command_pages() < floor {
            return Err("low command pages during wide_moe prewarm".into());
        }
        let bank_ref = &self.bank;
        let slot_h = match expert_class {
            ExpertClass::Reading => self.prefill_options.tiles.slot_rows(sub_rows),
            ExpertClass::Writing => crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
        };
        let sram_base = live.sram_base;
        let pair_caps = self.v2_dispatch.for_tile(expert_class == ExpertClass::Reading, sub_rows);
        let moe_sram = self.arena.moe_sram;
        let packed = self
            .arena
            .packed
            .as_ref()
            .filter(|_| self.arena.formats.lbf16_trunk);
        let prefill_chain = self.prefill_chain;
        let dag_order = self.prefill_options.dag_order;
        let stage_order = self.stage_order;
        let mut routes = self.routes.as_mut();
        let mut v2_kind = None;
        let want_capture_sched = self.served_route_capture.as_ref()
            .is_some_and(|cap| cap.needs_schedule(block_idx, expert_class, sub_rows));
        let mut captured_sched: Option<Box<route_capture::CapturedV2SchedInfo>> = None;
        let mut build = || admit_secondary_wide_moe_with_reserve(
            optional_secondary,
            &mut live.session,
            |s| secondary_room(s, reserve),
            |session| {
                let sched = open_wide_moe_schedule_with_caps(
                    expert_class,
                    &m_cfg,
                    work_base,
                    routes.take(),
                    pair_caps,
                    slot_h,
                    sub_rows,
                    Some(sram_base),
                    scales_normal,
                    v2_spans,
                    moe_sram,
                )?;
                v2_kind = v2_spans.map(|_| V2MoeProgramKind::of(sub_rows, sched.has_v2_compact()));
                if want_capture_sched {
                    captured_sched = route_capture::CapturedV2SchedInfo::from_schedule(&sched);
                }
                if let Some(p) = packed {
                    return p.prepare_wide(
                        session,
                        bank_ref,
                        base,
                        &sched,
                        &m_cfg,
                        &mw,
                        [r_block_in, r_post_mixer, r_out],
                        stage_order,
                    );
                }
                let mut dags = Vec::with_capacity(sched.program_count());
                let built = sched.prefill_groups(prefill_chain).try_for_each(|group| {
                    let pi = group.start;
                    let dag = prefill_chain::prepare(
                        dag_order,
                        session,
                        bank_ref,
                        &sched,
                        group,
                        stage_order,
                        &m_cfg,
                        &mw,
                        [r_block_in, r_post_mixer, r_out],
                    )
                    .map_err(|e| format!("prewarm WideMoe blk {block_idx} T={sub_rows} p={pi}: {e}"))?;
                    dags.push(dag);
                    session
                        .verify_program(&dags[dags.len() - 1])
                        .map_err(|e| format!("prewarm verify WideMoe blk {block_idx} T={sub_rows} p={pi}: {e}"))
                });
                if let Err(e) = built {
                    return Err(undone(e, release(session, dags)));
                }
                if self.profile_enabled {
                    prefill_room::record_wide_build(self.arena.rank, key, true, &dags, session, &sched);
                }
                Ok(dags)
            },
            |session, dags| release(session, dags),
        );
        #[cfg(feature = "rapid-stage")]
        let (dags, rapid_recorded) = rapid::record_kernels(&mut build);
        #[cfg(not(feature = "rapid-stage"))]
        let dags = build();
        let dags = dags?;
        let gone = Released::default();
        let kept = cache_wide_moe(
            &mut self.wide_moe_cache, &self.prefill_cache, &live.sram_guard, key, dags,
            |old| gone.note(release(&mut live.session, old)),
        );
        self.wide_moe_v2_kinds
            .retain(|k, _| self.wide_moe_cache.contains(k));
        inserted("prewarm wide_moe_cache", kept, &gone, |dags| release(&mut live.session, dags))?;
        if let Some(cap) = self.served_route_capture.as_mut() {
            cap.retain_keys(|k| self.wide_moe_cache.contains(k));
            cap.note_compiled_sched(key, captured_sched)?;
        }
        #[cfg(feature = "rapid-stage")]
        self.rapid_wide_moe_kernels.insert(key, rapid_recorded);
        Ok(Some((key, v2_kind)))
    }

    /// Executes one wide (`T = 1..=1,024`) routed MoE sublayer through N2's `WideMoeSchedule`
    /// interface, caching compiled `PreparedDag`s per `(block_idx, sub_rows, expert_class,
    /// tensor addresses)` so tiles `1..N`, all lanes, and all context buckets `0..1M` pay
    /// `0.00 ms` host prepare. Shared seam called by both `exec_lane_rows` and N3's `prefill_cache`.
    ///
    /// Beside a writer (`between.wanted()`) it runs one program at a time and lets steps in after
    /// each. Not with the V2 experts: their weight banks stay in SRAM from program to program.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_cached_wide_moe(
        &mut self,
        block_idx: usize,
        mp: &MoeWeightsPlan,
        ffn_slice: SpanSlice,
        sub_rows: u32,
        expert_class: ExpertClass,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        work_base: Span,
        between: &mut dyn TileBreak<Self>,
    ) -> Result<(), String> {
        let mut pinned_wide: Option<WideMoeCacheKey> = None;
        let res = self.run_cached_wide_moe_inner(
            block_idx,
            mp,
            ffn_slice,
            sub_rows,
            expert_class,
            r_block_in,
            r_post_mixer,
            r_out,
            work_base,
            between,
            &mut pinned_wide,
        );
        if let Some(k) = pinned_wide {
            self.wide_moe_cache.unpin(k);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cached_wide_moe_inner(
        &mut self,
        block_idx: usize,
        mp: &MoeWeightsPlan,
        ffn_slice: SpanSlice,
        sub_rows: u32,
        expert_class: ExpertClass,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        work_base: Span,
        between: &mut dyn TileBreak<Self>,
        pinned_wide: &mut Option<WideMoeCacheKey>,
    ) -> Result<(), String> {
        let whole = self.arena.formats.lbf16_trunk || self.moe_v2_plans.contains_key(&block_idx) || self.arena.step_mem.is_none();
        let mut from = 0;
        loop {
            let one = !whole && !self.bypass_decode_cache && between.wanted();
            let next = self.run_wide_moe_programs(
                block_idx, mp, ffn_slice, sub_rows, expert_class, r_block_in, r_post_mixer, r_out,
                work_base, from, one, pinned_wide,
            )?;
            let Some(next) = next else { return Ok(()) };
            from = next;
            self.let_steps_in(between)?;
        }
    }

    /// Runs the programs of one wide MoE sublayer from number `from` on, or only that one, and
    /// returns the number of the next, if any is left.
    ///
    /// Programs a step pushed out of the cache may get other route words when they are compiled
    /// again, so the pass then starts over: nothing it reads has been written yet.
    // TODO(proof #1217): every program of a pass that writes its output belongs to the
    // same compilation as the one that wrote its route words.
    #[allow(clippy::too_many_arguments)]
    fn run_wide_moe_programs(
        &mut self,
        block_idx: usize,
        mp: &MoeWeightsPlan,
        ffn_slice: SpanSlice,
        sub_rows: u32,
        expert_class: ExpertClass,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        work_base: Span,
        mut from: usize,
        one: bool,
        pinned_wide: &mut Option<WideMoeCacheKey>,
    ) -> Result<Option<usize>, String> {
        let base = self.arena_base()?;
        let m_cfg = self.moe_cfgs[&block_idx].clone();
        let block_span = ffn_slice.bind(base)?;
        let (mw, v2_spans) = if let Some(v2p) = self.moe_v2_plans.get(&block_idx) {
            let (mw, v2s) = v2p.bind(block_span)?;
            (mw, Some(v2s))
        } else {
            (mp.bind(block_span)?, None)
        };
        let scales_normal = self
            .moe_scales_normal
            .get(&block_idx)
            .copied()
            .unwrap_or([false, false]);
        let sram_ranges = if self.arena.formats.lbf16_trunk {
            vec![SramRange::new("trunk_wide", 0, DSA_SRAM_ARENA_BYTES)?]
        } else if v2_spans.is_some() {
            vec![SramRange::new("v2_sram_b", 0, 2 * V2_SRAM_BANK_MAX_BYTES)?]
        } else {
            Vec::new()
        };
        let key = wide_moe_key(
            block_idx, sub_rows, expert_class, [r_block_in, r_post_mixer, r_out, work_base],
        );
        let mut keep = self.keep_wide(&key, one)?;
        let full_wide_rows = self.max_wide_sub_rows();
        let beside = match keep {
            Keep::Beside => self.stage_prefill_pool_budget(sub_rows, sub_rows)?.one_moe + BESIDE_SPARE_PAGES,
            _ => 0,
        };

        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let bank_ref = &self.bank;

        let sram = live.sram_base;
        let slot_h = match expert_class {
            ExpertClass::Reading => self.prefill_options.tiles.slot_rows(sub_rows),
            ExpertClass::Writing => crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
        };
        let pair_caps = self.v2_dispatch.for_tile(expert_class == ExpertClass::Reading, sub_rows);
        let want_capture_sched = self.served_route_capture.as_ref()
            .is_some_and(|cap| cap.needs_schedule(block_idx, expert_class, sub_rows));
        let compile_dags = |session: &mut DagSession,
                            routes: Option<&mut Routes>|
         -> Result<(Vec<PreparedDag>, Option<V2MoeProgramKind>, Option<Box<route_capture::CapturedV2SchedInfo>>), String> {
            let sched = open_wide_moe_schedule_with_caps(
                expert_class,
                &m_cfg,
                work_base,
                routes,
                pair_caps,
                slot_h,
                sub_rows,
                Some(sram),
                scales_normal,
                v2_spans,
                self.arena.moe_sram,
            )?;
            let v2_kind = v2_spans.map(|_| V2MoeProgramKind::of(sub_rows, sched.has_v2_compact()));
            let cap_info = if want_capture_sched {
                route_capture::CapturedV2SchedInfo::from_schedule(&sched)
            } else {
                None
            };
            if let Some(p) = self.arena.packed.as_ref().filter(|_| self.arena.formats.lbf16_trunk) {
                let dags = p.prepare_wide(
                    session,
                    bank_ref,
                    base,
                    &sched,
                    &m_cfg,
                    &mw,
                    [r_block_in, r_post_mixer, r_out],
                    self.stage_order,
                )?;
                return Ok((dags, v2_kind, cap_info));
            }
            let mut dags = Vec::with_capacity(sched.program_count());
            let built = sched.prefill_groups(self.prefill_chain).try_for_each(|group| {
                let pi = group.start;
                let dag = prefill_chain::prepare(
                    self.prefill_options.dag_order,
                    session,
                    bank_ref,
                    &sched,
                    group,
                    self.stage_order,
                    &m_cfg,
                    &mw,
                    [r_block_in, r_post_mixer, r_out],
                )
                .map_err(|e| format!("WideMoe blk {block_idx} T={sub_rows} p={pi}/{}: {e}", sched.program_count()))?;
                dags.push(dag);
                session.verify_program(&dags[dags.len() - 1])
                    .map_err(|e| format!("verify WideMoe blk {block_idx} T={sub_rows} p={pi}: {e}"))
            });
            match built {
                Ok(()) => {
                    if self.profile_enabled {
                        prefill_room::record_wide_build(self.arena.rank, key, false, &dags, session, &sched);
                    }
                    Ok((dags, v2_kind, cap_info))
                }
                Err(e) => Err(undone(e, release(session, dags))),
            }
        };

        // Experts of a second width only take room that other prompt programs give up.
        // TODO(proof #1217): `Beside` releases no expert and no decode program.
        if keep == Keep::Beside {
            #[cfg(feature = "rapid-stage")]
            if !self.rapid_prefill_donors.is_empty() && live.session.free_command_pages() < beside {
                ensure_idle_for_eviction(&live.sram_guard)?;
                release_detached_donors(&mut self.rapid_prefill_donors, &mut live.session)
                    .map_err(|e| e.to_string())?;
            }
            let gone = Released::default();
            let made = gone.behind(reclaim_prefill_only_for_pool_pin(
                &mut self.prefill_cache,
                &live.sram_guard,
                &[],
                |k| k.full_only,
                &mut live.session,
                |s| s.free_command_pages(),
                beside,
                |s, old| gone.note(old.release(s)),
            ))?;
            let entries = self.wide_moe_cache.stats().entries;
            if !made.fits_without_touching_pinned_caches || entries >= self.wide_moe_cache.capacity() {
                keep = Keep::Never;
            }
        }
        // Hits, writes and suspended groups were already classified as Always.
        if keep == Keep::LastShort {
            let released = release_other_transient_reads(
                &mut self.wide_moe_cache,
                sub_rows,
                full_wide_rows,
                self.prefill_options.resident_tail,
                &live.sram_guard,
                &mut live.session,
                |s, old| release(s, old),
            )?;
            if released > 0 {
                self.wide_moe_v2_kinds
                    .retain(|k, _| self.wide_moe_cache.contains(k));
                if let Some(cap) = self.served_route_capture.as_mut() {
                    cap.retain_keys(|k| self.wide_moe_cache.contains(k));
                }
                #[cfg(feature = "rapid-stage")]
                self.rapid_wide_moe_kernels
                    .retain(|k, _| self.wide_moe_cache.contains(k));
            }
            if !secondary_room(&live.session, MIN_FREE_CMD_PAGES_FOR_COMPILE)
                || self.wide_moe_cache.stats().entries >= self.wide_moe_cache.capacity()
            {
                keep = Keep::Never;
            }
        }
        // A secondary cache miss can discover a shortfall only after the
        // complete group is bound. Run it once without caching or rebuilding.
        // Keep::Beside never serves partial, yieldable groups.
        let mut run_once = |live: &mut LiveCardSession, dags: Vec<PreparedDag>,
                            v2_kind: Option<V2MoeProgramKind>, t_p0: Instant,
                            cap_info: Option<Box<route_capture::CapturedV2SchedInfo>>,
                            routes: Option<&Routes>,
                            #[cfg(feature = "rapid-stage")] rapid_recorded: &BTreeMap<String, usize>| {
            #[cfg(feature = "rapid-stage")]
            rapid::note_uncached_kernels(rapid_recorded);
            if let Some(kind) = v2_kind {
                self.v2_moe_selection.of_mut(expert_class).note_compiled(kind, 1);
            }
            let t_p1 = Instant::now();
            let refs: Vec<&PreparedDag> = dags.iter().collect();
            let mut run_res = live.run_sequence_guarded(
                &format!("wide_moe_uncached_blk{block_idx}_T{sub_rows}"),
                &sram_ranges,
                true,
                &refs,
            );
            if run_res.is_ok() {
                if let (Some(cap), Some(tile_ctx)) = (self.served_route_capture.as_mut(), self.active_served_tile) {
                    if cap.should_capture(block_idx, expert_class, tile_ctx.cur_pos, sub_rows) {
                        run_res = match (self.moe_v2_plans.get(&block_idx), v2_spans, cap_info) {
                            (Some(v2_plan), Some(v2_sp), Some(info)) => cap.capture_after_run(
                                live, routes, &self.spec, self.arena.rank, block_idx,
                                m_cfg.dim, m_cfg.num_streams,
                                tile_ctx, sub_rows, v2_plan, v2_sp, *info, r_block_in, r_post_mixer, r_out,
                            ),
                            _ => Err(format!("served route capture missing V2 plan or schedule info on uncached block {block_idx}")),
                        };
                    }
                }
            }
            let t_p2 = Instant::now();
            let n_dags = dags.len() as u32;
            let rel_res = release(&mut live.session, dags).map_err(|e| format!("release uncached WideMoe: {e}"));
            let t_p3 = Instant::now();
            self.step_profile.prepare_us += (t_p1 - t_p0).as_secs_f64() * 1e6;
            self.step_profile.run_us += (t_p2 - t_p1).as_secs_f64() * 1e6;
            self.step_profile.release_us += (t_p3 - t_p2).as_secs_f64() * 1e6;
            self.step_profile.dag_count += n_dags;
            both(run_res, rel_res).map_err(|e| e.to_string())?;
            if let Some(kind) = v2_kind {
                self.v2_moe_selection.of_mut(expert_class).note_executed(kind, 1);
            }
            Ok(None)
        };
        if keep != Keep::Never {
            if !self.wide_moe_cache.contains(&key) {
                from = 0;
                let t_p0 = Instant::now();
                #[cfg(feature = "rapid-stage")]
                let mut rapid_recorded = BTreeMap::new();
                let (dags, v2_kind, cap_info) = prepare_stage_program(
                    live, self.arena.rank, "wide_moe", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &mut self.decode_packed_cache, &[],
                    #[cfg(feature = "rapid-stage")]
                    &mut self.rapid_prefill_donors,
                    PrepareMode::of_prompt(self.prefill_options.tiles, false),
                    |session, _| {
                        compile_wide_moe_attempt(
                            #[cfg(feature = "rapid-stage")]
                            &mut rapid_recorded,
                            || compile_dags(session, self.routes.as_mut()),
                        )
                    },
                )?;
                if (keep == Keep::Beside && !secondary_room(&live.session, BESIDE_SPARE_PAGES))
                    || (keep == Keep::LastShort && !secondary_room(&live.session, MIN_FREE_CMD_PAGES_FOR_COMPILE))
                {
                    return run_once(
                        live, dags, v2_kind, t_p0, cap_info, self.routes.as_ref(),
                        #[cfg(feature = "rapid-stage")]
                        &rapid_recorded,
                    );
                }
                self.step_profile.prepare_us += t_p0.elapsed().as_secs_f64() * 1e6;
                let gone = Released::default();
                let kept = cache_wide_moe(
                    &mut self.wide_moe_cache, &self.prefill_cache, &live.sram_guard, key, dags,
                    |old| gone.note(release(&mut live.session, old)),
                );
                self.wide_moe_v2_kinds
                    .retain(|k, _| self.wide_moe_cache.contains(k));
                inserted("wide_moe_cache", kept, &gone, |dags| release(&mut live.session, dags))?;
                if let Some(cap) = self.served_route_capture.as_mut() {
                    cap.retain_keys(|k| self.wide_moe_cache.contains(k));
                    cap.note_compiled_sched(key, cap_info)?;
                }
                if let Some(kind) = v2_kind {
                    self.wide_moe_v2_kinds.insert(key, kind);
                    self.v2_moe_selection.of_mut(expert_class).note_compiled(kind, 1);
                }
                #[cfg(feature = "rapid-stage")]
                self.rapid_wide_moe_kernels.insert(key, rapid_recorded);
            }
            #[cfg(feature = "rapid-stage")]
            if let Some(km) = self.rapid_wide_moe_kernels.get(&key) {
                rapid::note_cached_kernels(rapid::CacheKey::WideMoe(key), km);
            }
            if pinned_wide.is_none() {
                let _ = self.wide_moe_cache.pin(key);
                *pinned_wide = Some(key);
            }
            let dags = self
                .wide_moe_cache
                .get_hit(&key)
                .ok_or("cached WideMoe program vanished")?;
            let dags_len = dags.len();
            let upto = if one { from + 1 } else { dags_len };
            let refs: Vec<&PreparedDag> = dags
                .get(from..upto)
                .ok_or_else(|| format!("WideMoe blk {block_idx} has no program {from}"))?
                .iter()
                .collect();
            let refs_len = refs.len() as u32;
            let t_r0 = Instant::now();
            live.run_sequence_guarded(
                &format!("wide_moe_cached_blk{block_idx}_T{sub_rows}"),
                &sram_ranges,
                true,
                &refs,
            )?;
            if from == 0 && upto == dags_len {
                if let (Some(cap), Some(tile_ctx)) = (self.served_route_capture.as_mut(), self.active_served_tile) {
                    if cap.should_capture(block_idx, expert_class, tile_ctx.cur_pos, sub_rows) {
                        let (Some(v2_plan), Some(v2_sp)) = (self.moe_v2_plans.get(&block_idx), v2_spans) else {
                            return Err(format!("served route capture missing V2 plan on block {block_idx}"));
                        };
                        let info = cap.sched_info(&key).ok_or_else(|| {
                            format!("served route capture missing compiled V2 schedule info for block {block_idx} T={sub_rows}")
                        })?;
                        cap.capture_after_run(
                            live, self.routes.as_ref(), &self.spec, self.arena.rank, block_idx,
                            m_cfg.dim, m_cfg.num_streams,
                            tile_ctx, sub_rows, v2_plan, v2_sp, info, r_block_in, r_post_mixer, r_out,
                        )?;
                    }
                }
            }
            if from == 0 {
                if let Some(&kind) = self.wide_moe_v2_kinds.get(&key) {
                    self.v2_moe_selection.of_mut(expert_class).note_executed(kind, 1);
                }
            }
            self.step_profile.run_us += t_r0.elapsed().as_secs_f64() * 1e6;
            self.step_profile.dag_count += refs_len;
            return Ok((upto < dags_len).then_some(upto));
        }

        // Programs that do not stay: compile, run, release.
        // Only ever asked for as a whole: `one` needs the programs to stay.
        let t_p0 = Instant::now();
        #[cfg(feature = "rapid-stage")]
        let mut rapid_recorded = BTreeMap::new();
        let (dags, v2_kind, cap_info) = prepare_stage_program(
            live, self.arena.rank, "wide_moe_uncached", self.profile_enabled,
            &mut self.wide_moe_cache, &mut self.prefill_cache,
            &mut self.decode_cache, &mut self.mtp_cache, &mut self.decode_packed_cache, &[],
            #[cfg(feature = "rapid-stage")]
            &mut self.rapid_prefill_donors,
            PrepareMode::of_prompt(self.prefill_options.tiles, false),
            |session, _| {
                compile_wide_moe_attempt(
                    #[cfg(feature = "rapid-stage")]
                    &mut rapid_recorded,
                    || compile_dags(session, self.routes.as_mut()),
                )
            },
        )?;
        run_once(
            live, dags, v2_kind, t_p0, cap_info, self.routes.as_ref(),
            #[cfg(feature = "rapid-stage")]
            &rapid_recorded,
        )
    }

    /// Physical program width. All positions and transport lengths stay logical.
    // TODO(proof #1217): padding fits the same border bank and never applies to a writing step.
    pub(super) fn prompt_width(&self, cur_pos: u64, rows: u32, offset: u32, class: ExpertClass) -> u32 {
        if self.prefill_options.mask_tail && class == ExpertClass::Reading && rows > 16 {
            tail_width_at(
                cur_pos,
                rows,
                self.arena.border_rows.saturating_sub(offset),
                self.prefill_options.resident_tail,
            )
        } else {
            rows
        }
    }

    /// The prepared program that one wide segment of a tile runs. `fits` is what
    /// [`can_use_cached_prefill`] gave for it, `outputs` are all hidden rows and the last row's head.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_key(
        &self,
        lane: usize,
        cur_pos: u64,
        sub_rows: u32,
        border_row_offset: u32,
        fits: (u32, u32),
        outputs: (bool, bool),
        expert_class: ExpertClass,
    ) -> Result<PrefillProgramKey, String> {
        let slots = self.bound_lane(lane)?.gdp.first().map_or(2, |g| g.slots);
        Ok(PrefillProgramKey {
            full_only: false,
            lane,
            sub_rows,
            border_row_offset,
            ctx_bucket: full_tile_bucket(sub_rows, fits.0, self.arena.lane_state.capacity_len as u32),
            state_parity: ((cur_pos / u64::from(GDP_CHUNK_TOKENS)) % u64::from(slots)) as u8,
            conv_slot_in: fits.1,
            want_all_hidden: outputs.0 || (outputs.1 && self.arena.formats.lbf16_head),
            want_last_row_head: outputs.1 && !self.arena.formats.lbf16_head,
            expert_class,
        })
    }

    /// Compiles the prefill program of `key` unless it is there already.
    /// Returns false when the masked build declined before dispatch.
    pub(super) fn ensure_prefill_program(&mut self, key: PrefillProgramKey) -> Result<bool, String> {
        let bound_lane = self.bound_lane(key.lane)?;
        let base = self.arena_base()?;
        let sram_arena = self.sram_arena().ok();
        let use_wide_moe = self.routes.is_some();

        if !self.prefill_cache.contains(&key) {
            let t0 = Instant::now();
            // (looked up first: the program it comes from may be the next one to go)
            let (mut donor, built_pages) = self.prefill_donor(key)?.unzip();
            let pin_budget = if self.prefill_pool_pin {
                Some(self.stage_prefill_pool_budget(key.sub_rows, key.ctx_bucket)?)
            } else {
                None
            };
            let shared;
            #[cfg(feature = "rapid-stage")]
            let mut rapid_recorded = BTreeMap::new();
            let compiled = {
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                if let Some(budget) = pin_budget {
                    let target_free = budget.target_for_build(
                        &mut donor, built_pages.flatten(), live.session.free_command_pages(),
                        |local| {
                            ensure_idle_for_eviction(&live.sram_guard)?;
                            let returned = local.map_or(Ok(()), |d| d.release_if_unique(&mut live.session));
                            #[cfg(feature = "rapid-stage")]
                            let returned = both(returned, release_detached_donors(&mut self.rapid_prefill_donors, &mut live.session));
                            returned.map_err(|e| e.to_string())
                        },
                    )?;
                    // Proactively evict ONLY stale/unpinned prefill_cache buckets BEFORE compiling
                    // so wide_moe_cache and decode_cache experience zero evictions.
                    let gone = Released::default();
                    let chk = gone.behind(reclaim_prefill_only_for_pool_pin(
                        &mut self.prefill_cache,
                        &live.sram_guard,
                        &[],
                        |k| k.full_only,
                        &mut live.session,
                        |s| s.free_command_pages(),
                        target_free,
                        |s, old| gone.note(old.release(s)),
                    ))?;
                    if self.profile_enabled && chk.evicted_prefill > 0 {
                        write_stage_stderr_line(&format!(
                            "[PROFILE pool_pin stage {}] pre-evicted {} prefill bucket(s) target={} free={} wide={} decode={}\n",
                            self.arena.rank,
                            chk.evicted_prefill,
                            chk.target_free,
                            live.session.free_command_pages(),
                            self.wide_moe_cache.stats().entries,
                            self.decode_cache.stats().entries,
                        ));
                    }
                }
                shared = donor.is_some();
                let compiled = prepare_stage_program(
                    live, self.arena.rank, "prefill", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &mut self.decode_packed_cache, &[],
                    #[cfg(feature = "rapid-stage")]
                    &mut self.rapid_prefill_donors,
                    PrepareMode::of_prompt(self.prefill_options.tiles, true),
                    |session, _| {
                        let mut returned = Ok(());
                        // A donor is held for one attempt. Making room comes next, and a program
                        // that a donor still holds would keep its pages when its entry goes.
                        let built = one_attempt(&mut donor, session, |session, donor| {
                            #[cfg(feature = "rapid-stage")]
                            {
                                let (res, kmap) = rapid::record_kernels(|| compile_cached_prefill_program(
                                    session,
                                    &mut self.bank,
                                    &self.spec,
                                    &self.arena,
                                    base,
                                    sram_arena,
                                    &bound_lane,
                                    self.gdp_geom,
                                    self.dsa_geom,
                                    &self.dense_cfgs,
                                    &self.moe_cfgs,
                                    &self.gdp_index_of_block,
                                    &self.sparse_index_of_block,
                                    key,
                                    use_wide_moe,
                                    self.prefill_options,
                                    self.stage_order,
                                    donor,
                                ));
                                if res.is_ok() {
                                    rapid_recorded = kmap;
                                }
                                return res;
                            }
                            #[cfg(not(feature = "rapid-stage"))]
                            compile_cached_prefill_program(
                                session,
                                &mut self.bank,
                                &self.spec,
                                &self.arena,
                                base,
                                sram_arena,
                                &bound_lane,
                                self.gdp_geom,
                                self.dsa_geom,
                                &self.dense_cfgs,
                                &self.moe_cfgs,
                                &self.gdp_index_of_block,
                                &self.sparse_index_of_block,
                                key,
                                use_wide_moe,
                                self.prefill_options,
                                self.stage_order,
                                donor,
                            )
                        }, |gone, session| {
                            returned = gone.map_or(Ok(()), |d| d.release_if_unique(session));
                        });
                        built.map_err(|e| PrepareError::released(e).rolled_back(returned))
                    },
                );
                let returned = donor.map_or(Ok(()), |donor| donor.release_if_unique(&mut live.session));
                #[cfg(feature = "rapid-stage")]
                let returned = if compiled.is_err() && live.sram_guard.is_idle() {
                    both(returned, release_detached_donors(&mut self.rapid_prefill_donors, &mut live.session))
                } else {
                    returned
                };
                settled(compiled, returned, |p| p.map_or(Ok(()), |p| p.release(&mut live.session)))?
            };
            self.step_profile.prepare_us += t0.elapsed().as_secs_f64() * 1e6;
            let Some(compiled) = compiled else { return Ok(false) };
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let free_after = live.session.free_command_pages();
            let used_after = live.session.command_footprint().command_pages;
            let n_dags = compiled.prepared_dag_count();
            let n_steps = compiled.steps.len();
            let n_nodes = compiled.total_nodes;
            let gone = Released::default();
            let kept = self
                .prefill_cache
                .try_insert_miss(key, compiled, &[], |old| gone.note(old.release(&mut live.session)))
                .map(drop);
            inserted("prefill_cache", kept, &gone, |p| p.release(&mut live.session))?;
            #[cfg(feature = "rapid-stage")]
            self.rapid_prefill_kernels.insert(key, rapid_recorded);
            if self.profile_enabled {
                write_stage_stderr_line(&format!(
                    "[PROFILE prefill_cache stage {}] MISS lane={} T={} ctx_bucket={} par={} cs={} wide_moe={} shared={shared} | dags={} steps={} nodes={} prep={:.2}ms | cmd_pages={} free_pages={} entries={}\n",
                    self.arena.rank,
                    key.lane,
                    key.sub_rows,
                    key.ctx_bucket,
                    key.state_parity,
                    key.conv_slot_in,
                    use_wide_moe,
                    n_dags,
                    n_steps,
                    n_nodes,
                    t0.elapsed().as_secs_f64() * 1e3,
                    used_after,
                    free_after,
                    self.prefill_cache.stats().entries,
                ));
            }
        }
        #[cfg(feature = "rapid-stage")]
        if let Some(km) = self.rapid_prefill_kernels.get(&key) {
            rapid::note_cached_kernels(rapid::CacheKey::Prefill(key), km);
        }
        Ok(true)
    }

    /// Executes one chunk-aligned wide prefill segment (`sub_rows >= 32`, multiple of 16,
    /// `cur_pos % 16 == 0`) via [`prefill_cache`] (0 ms prepare on hit, 1 control-slab upload,
    /// 1 `DagSession::run_sequence` across fused GDP/Sparse/FFN + R1 #11 fused wres DAGs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_cached_prefill_segment(
        &mut self,
        lane: usize,
        cur_pos: u64,
        sub_rows: u32,
        valid_rows: u32,
        input_tokens: &[i32],
        mtp_prime_tokens: &[i32],
        border_row_offset: u32,
        ctx_bucket: u32,
        conv_slot_in: u32,
        want_all_hidden: bool,
        want_last_row_head: bool,
        expert_class: ExpertClass,
        out: &mut LaneRowsOutput,
        between: &mut dyn TileBreak<Self>,
    ) -> Result<bool, String> {
        let mut pinned_prefill: Option<PrefillProgramKey> = None;
        let res = self.exec_cached_prefill_segment_inner(
            lane,
            cur_pos,
            sub_rows,
            valid_rows,
            input_tokens,
            mtp_prime_tokens,
            border_row_offset,
            ctx_bucket,
            conv_slot_in,
            want_all_hidden,
            want_last_row_head,
            expert_class,
            out,
            between,
            &mut pinned_prefill,
        );
        if let Some(k) = pinned_prefill {
            self.prefill_cache.unpin(k);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_cached_prefill_segment_inner(
        &mut self,
        lane: usize,
        cur_pos: u64,
        sub_rows: u32,
        valid_rows: u32,
        input_tokens: &[i32],
        mtp_prime_tokens: &[i32],
        border_row_offset: u32,
        ctx_bucket: u32,
        conv_slot_in: u32,
        want_all_hidden: bool,
        want_last_row_head: bool,
        expert_class: ExpertClass,
        out: &mut LaneRowsOutput,
        between: &mut dyn TileBreak<Self>,
        pinned_prefill: &mut Option<PrefillProgramKey>,
    ) -> Result<bool, String> {
        let key = self.prefill_key(
            lane, cur_pos, sub_rows, border_row_offset, (ctx_bucket, conv_slot_in),
            (want_all_hidden, want_last_row_head), expert_class,
        )?;
        let key = select_prompt(key, valid_rows, |k| self.prefill_cache.contains(k));
        let is_first_stage = self.arena.rank == 0;
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;
        let mut times = mixer_timing::TileTimes::begin(self.arena.rank, lane, cur_pos, sub_rows, valid_rows, key.ctx_bucket);
        if !self.ensure_prefill_program(key)? {
            return Ok(false);
        }
        let _ = self.prefill_cache.pin(key);
        *pinned_prefill = Some(key);

        let (ctrl_slab, ctrl_bytes, next_conv_slot, all_hidden, last_head, block_work, step_count) = {
            let prog = self
                .prefill_cache
                .get_hit(&key)
                .ok_or("cached prefill program vanished")?;
            let packed = prog.ctrl.validate_and_pack(
                cur_pos,
                valid_rows,
                u64::from(self.arena.lane_state.context_len),
                ctx_bucket,
                self.spec.vocab_size,
                is_first_stage,
                input_tokens,
            )?;
            (
                prog.ctrl.slab,
                packed,
                prog.next_conv_slot,
                prog.all_hidden,
                prog.last_head,
                prog.block_work,
                prog.steps.len(),
            )
        };
        self.upload_bytes(ctrl_slab, &ctrl_bytes)?;
        if let Some(t) = &mut times {
            t.ready();
        }

        // Interleave consecutive cached PreparedDags (`run_sequence_streamed`) with shared
        // lane- & ctx_bucket-independent `run_cached_wide_moe` steps.
        let mut step_idx = 0usize;
        while step_idx < step_count {
            let next_wm = {
                let prog = self
                    .prefill_cache
                    .get_hit(&key)
                    .ok_or("cached prefill program vanished")?;
                match &prog.steps[step_idx] {
                    CachedPrefillStep::WideMoe(wm) => Some(*wm),
                    CachedPrefillStep::Prepared(_) | CachedPrefillStep::SplitLoop(_) => {
                        let end = step_idx + prog.steps[step_idx..]
                            .iter()
                            .take_while(|s| !matches!(s, CachedPrefillStep::WideMoe(_)))
                            .count();
                        let keys = cur_pos + u64::from(valid_rows);
                        let order = prog.sequence(&prog.steps[step_idx..end], keys);
                        let refs: Vec<&PreparedDag> = order.iter().map(|&dag| prog.dag_ref(dag)).collect();
                        let t_run = Instant::now();
                        {
                            let mut guard =
                                self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                            let live = guard
                                .as_mut()
                                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                            let sparse_sram = if self.arena.moe_sram || self.arena.formats.lbf16_trunk || sub_rows >= 64 && key.ctx_bucket > 32_768 {
                                vec![SramRange::new("sparse_sram_arena", 0, DSA_SRAM_ARENA_BYTES)?]
                            } else {
                                Vec::new()
                            };
                            let name = format!("cached_prefill_plain_s{}_T{sub_rows}", self.arena.rank);
                            match &mut times {
                                None => live.run_sequence_guarded(&name, &sparse_sram, true, &refs)?,
                                Some(t) => {
                                    let ran = live.run_mixers_timed(&name, &sparse_sram, t.marked(), &refs)?;
                                    let experts = match prog.steps.get(end) {
                                        Some(CachedPrefillStep::WideMoe(wm)) => Some(wm.block_idx),
                                        _ => None,
                                    };
                                    t.sequence(experts, t_run, order.iter().map(|&dag| prog.roles(dag)).collect(), ran);
                                }
                            }
                        }
                        self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
                        self.step_profile.dag_count += refs.len() as u32;
                        step_idx = end;
                        None
                    }
                }
            };
            if let Some(wm) = next_wm {
                let blk = &self.arena.blocks[wm.stage_block_idx];
                let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) = (&blk.ffn_slice, &blk.ffn)
                else {
                    return Err(format!(
                        "cached prefill WideMoe step missing ShortcutMoe weights on block {}",
                        wm.block_idx
                    ));
                };
                let mp_clone = mp.clone();
                let fsl_copy = *fsl;
                let run_before = self.step_profile.run_us;
                let t_experts = times.is_some().then(Instant::now);
                if self.served_route_capture.is_some() {
                    self.active_served_tile = Some(route_capture::ActiveServedTile { cur_pos, valid_rows });
                }
                let wm_res = self.run_cached_wide_moe(
                    wm.block_idx,
                    &mp_clone,
                    fsl_copy,
                    sub_rows,
                    expert_class,
                    wm.r_block_in,
                    wm.r_post_mixer,
                    wm.r_out,
                    wm.work_base,
                    between,
                );
                if self.served_route_capture.is_some() {
                    self.active_served_tile = None;
                }
                wm_res?;
                if let (Some(t), Some(since)) = (&mut times, t_experts) {
                    t.experts(since);
                }
                self.step_profile.moe_us += (self.step_profile.run_us - run_before).max(0.0);
                step_idx += 1;
            }
            if step_idx < step_count {
                // Everything the tile holds now lies in its scratch and its lane. A step may have
                // pushed the program out of the cache; the same key gives the same addresses.
                let t_between = times.is_some().then(Instant::now);
                self.let_steps_in(between)?;
                if let (Some(t), Some(since)) = (&mut times, t_between) {
                    t.between(since);
                }
                if !self.ensure_prefill_program(key)? {
                    return Err("cannot replace a prompt program during execution".into());
                }
            }
        }

        if let Some(t) = times {
            t.end();
        }

        for slot in &mut self.lane_states[lane].conv_slot {
            *slot = next_conv_slot;
        }

        if is_last_stage {
            // Read `last_head` (`s_h1`, `s_l1` at start of `block_work`) FIRST before online MTP
            // priming reuses `block_work` while `s_hall` (strictly before `block_work`) stays live.
            // TODO(proof #1217): `s_h1`/`s_l1` downloads complete before `prime_mtp_from_hbm`
            // writes `block_work`, and `s_hall` is strictly disjoint from `block_work`.
            let mut last_row_h: Option<Vec<u16>> = None;
            if let Some((s_h1, s_l1)) = last_head {
                let hp = &self
                    .arena
                    .head
                    .as_ref()
                    .ok_or("last stage missing HeadWeightsPlan")?
                    .1;
                let (argmax, logits, h_bf16) = self.decode_head_outputs(
                    s_h1,
                    s_l1,
                    1,
                    hp.vocab_size,
                    hp.logits_in_fp32(),
                )?;
                out.argmax_tokens.extend(argmax);
                out.logits_f32.extend(logits);
                last_row_h = Some(h_bf16);
            }
            if self.arena.formats.lbf16_head && want_last_row_head {
                let h = last_prompt_row(
                    all_hidden.ok_or("missing LBF16 hidden rows")?, valid_rows, self.spec.dim,
                )?;
                let (ids, scores) = self.run_plain_lm_head(h, 1, block_work)?;
                out.argmax_tokens.extend(ids);
                if self.return_head_logits_f32 {
                    out.logits_f32.extend(scores);
                }
                last_row_h = Some(self.download_bf16(h)?);
            }
            if let Some(s_hall) = all_hidden.filter(|_| want_all_hidden) {
                if !mtp_prime_tokens.is_empty() && self.arena.mtp.is_some() {
                    let n_prime = u32::try_from(mtp_prime_tokens.len())
                        .map_err(|_| "mtp_prime_tokens len overflow")?;
                    if n_prime > valid_rows {
                        return Err(format!(
                            "cached prefill mtp_prime_tokens len {n_prime} > valid_rows {valid_rows}"
                        ));
                    }
                    self.prime_mtp_from_hbm(
                        lane,
                        cur_pos,
                        mtp_prime_tokens,
                        s_hall,
                        block_work,
                        true,
                    )?;
                    out.online_mtp_primed_rows = out
                        .online_mtp_primed_rows
                        .checked_add(n_prime)
                        .ok_or("online_mtp_primed_rows overflow")?;
                    out.last_hidden_bf16 = match last_row_h.take() {
                        Some(h1) if valid_rows - n_prime <= 1 => h1,
                        _ => self.unprimed_tail(s_hall, valid_rows, n_prime)?,
                    };
                } else {
                    out.last_hidden_bf16.extend(self.unprimed_tail(s_hall, valid_rows, 0)?);
                }
            } else if let Some(h1) = last_row_h {
                out.last_hidden_bf16.extend(h1);
            }
        }
        Ok(true)
    }
}

// Use at most one extra warm expert program for common irregular
// suffixes. The full width is still resident if the smaller one did not fit.
const FILE_TAIL_ROWS: u32 = 128;

#[cfg(test)]
fn tail_width(rows: u32, capacity: u32, resident: u32) -> u32 {
    tail_width_at(0, rows, capacity, resident)
}

// The small panel is prepared only up to PREPARED_LENGTH. Beyond it, building
// a new panel for a short suffix can evict all the full-tile programs.
fn tail_width_at(pos: u64, rows: u32, capacity: u32, resident: u32) -> u32 {
    let canonical = masked_width(rows, capacity);
    let full = if resident == 0 || rows <= 16 {
        0
    } else if !crate::decisions::kv_range_inside(pos, rows.into(), reclaim::PREPARED_LENGTH.into()) {
        PREFILL_MIXER_CHUNK_ROWS
    } else if resident == PREFILL_MIXER_CHUNK_ROWS && rows <= 32 {
        0
    } else if rows <= resident {
        resident
    } else {
        PREFILL_MIXER_CHUNK_ROWS
    };
    crate::decisions::pc_physical_width(
        u64::from(rows),
        u64::from(capacity),
        u64::from(canonical),
        u64::from(full),
    ) as u32
}

#[test]
fn long_masked_tails_reuse_a_full_tile_only_when_the_border_allows_it() {
    let end = u64::from(reclaim::PREPARED_LENGTH);
    for rows in 1..=PREFILL_MIXER_CHUNK_ROWS {
        let last = end - u64::from(rows);
        for resident in [0, FILE_TAIL_ROWS, PREFILL_MIXER_CHUNK_ROWS] {
            assert_eq!(
                tail_width_at(last, rows, 1024, resident),
                tail_width(rows, 1024, resident),
            );
            for pos in [last + 1, 66_560, 1_047_552, u64::MAX] {
                let want = if resident != 0 && rows > 16 { 1024 } else { masked_width(rows, 1024) };
                assert_eq!(tail_width_at(pos, rows, 1024, resident), want);
                assert_eq!(tail_width_at(pos, rows, rows, resident), rows);
                assert_eq!(tail_width_at(pos, rows, 1023, resident), masked_width(rows, 1023));
            }
        }
    }
    assert_eq!(tail_width_at(66_560, 37, 1024, FILE_TAIL_ROWS), 1024);
    assert_eq!(tail_width_at(13_216, 45, 1024, FILE_TAIL_ROWS), 128);
}

#[test]
fn masked_prefill_file_experts_reuse_the_warm_width_inside_the_border() {
    for rows in 1..=1024 {
        assert_eq!(tail_width(rows, 1024, 0), masked_width(rows, 1024));
        assert_eq!(tail_width(rows, 1024, 1024), match rows {
            1..=16 => rows,
            17..=32 => 32,
            _ => 1024,
        });
        assert_eq!(tail_width(rows, 1024, FILE_TAIL_ROWS), match rows {
            1..=16 => rows,
            17..=FILE_TAIL_ROWS => FILE_TAIL_ROWS,
            _ => 1024,
        });
        assert_eq!(tail_width(rows, rows, FILE_TAIL_ROWS), rows);
        assert_eq!(tail_width(rows, rows, 1024), rows);
        assert_eq!(tail_width(rows, 1023, 1024), masked_width(rows, 1023));
    }
    assert_eq!(tail_width(0, 1024, FILE_TAIL_ROWS), 0);
    assert_eq!(tail_width(1025, 4096, FILE_TAIL_ROWS), 1025);
}

// TODO(proof #1217): a canonical bucket covers all real rows without crossing a border.
// TODO(proof #1217): a failed wide-MoE preparation attempt discards its recorded Rapid kernel bindings and trace changes before retry.
fn compile_wide_moe_attempt<T>(
    #[cfg(feature = "rapid-stage")] rapid_recorded: &mut BTreeMap<String, usize>,
    compile: impl FnOnce() -> Result<T, String>,
) -> Result<T, PrepareError> {
    #[cfg(feature = "rapid-stage")]
    {
        let (built, kmap) = rapid::try_record_kernels(compile).map_err(PrepareError::released)?;
        *rapid_recorded = kmap;
        return Ok(built);
    }
    #[cfg(not(feature = "rapid-stage"))]
    compile().map_err(PrepareError::released)
}

pub(in crate::engine::nemochonk::cards) fn masked_width(rows: u32, capacity: u32) -> u32 {
    CANONICAL_WIDE_PREFILL_BUCKETS
        .iter()
        .rev()
        .copied()
        .find(|&w| rows > 16 && rows <= w && w <= capacity.min(PREFILL_MIXER_CHUNK_ROWS))
        .unwrap_or(rows)
}

#[test]
fn secondary_wide_moe_prewarms_against_the_actual_bound_size() {
    // The estimate just fits. The actual bind may be larger, including a
    // newly staged kernel. Releasing a rejected bind must return its pages.
    let fits = |free: &usize| crate::decisions::v2_moe_secondary_fits(
        *free as u64, 512, 8192, 512, SECONDARY_PREWARM_COMPACT_RESERVE_RUNS as u64,
    );
    for (actual, release_fails, admit) in [
        (861, false, true), (862, false, false), (1063, false, false), (1063, true, false),
    ] {
        let mut free = 512 + 861;
        let mut releases = 0;
        let result = admit_secondary_wide_moe_with_reserve(
            true, &mut free, fits,
            |left| { *left -= actual; Ok(actual) },
            |left, used| {
                releases += 1;
                if release_fails { return Err("failed page release".into()); }
                *left += used;
                Ok(())
            },
        );
        assert_eq!(result.is_ok(), admit);
        assert_eq!(releases, if admit { 0 } else { 1 });
        assert_eq!(free, if admit || release_fails { 1373 - actual } else { 1373 });
        assert_eq!(result.err().is_some_and(|e| left_something(&e)), release_fails);
    }
}

#[test]
fn secondary_wide_moe_prewarm_enforces_post_admission_contiguous_reserve_and_rolls_back() {
    #[derive(Clone, Debug)]
    struct ContiguousPool {
        total_runs: usize,
        holes: Vec<usize>,
        next_id: u64,
        allocs: BTreeMap<u64, usize>,
        fail_release_id: Option<u64>,
    }

    impl ContiguousPool {
        fn new(total_runs: usize, holes: &[usize]) -> Self {
            Self {
                total_runs,
                holes: holes.to_vec(),
                next_id: 1,
                allocs: BTreeMap::new(),
                fail_release_id: None,
            }
        }

        fn free_runs(&self) -> usize {
            self.holes.iter().sum()
        }

        fn largest_contiguous_runs(&self) -> usize {
            self.holes.iter().copied().max().unwrap_or(0)
        }

        fn alloc(&mut self, runs: usize) -> Result<u64, String> {
            let idx = self
                .holes
                .iter()
                .enumerate()
                .filter(|(_, &h)| h >= runs)
                .min_by_key(|(_, &h)| h)
                .map(|(i, _)| i)
                .ok_or_else(|| "CompactTableSpace".to_string())?;
            self.holes[idx] -= runs;
            let id = self.next_id;
            self.next_id += 1;
            self.allocs.insert(id, runs);
            Ok(id)
        }

        fn release(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
            let runs = self.allocs.remove(&id).ok_or("double or unknown release")?;
            if self.fail_release_id == Some(id) {
                return Err("table slot still busy".into());
            }
            if let Some(last) = self.holes.last_mut() {
                *last += runs;
            } else {
                self.holes.push(runs);
            }
            Ok(())
        }
    }

    // 0. Exact boundary predicate: non-Compact sessions (0 total runs) pass; Compact sessions
    //    require `largest_contiguous_runs >= 512` (512 passes, 511 fails).
    let headroom = |p: &ContiguousPool| crate::decisions::v2_moe_secondary_fits(
        512, 512, p.total_runs as u64, p.largest_contiguous_runs() as u64,
        SECONDARY_PREWARM_COMPACT_RESERVE_RUNS as u64,
    );
    assert!(headroom(&ContiguousPool::new(0, &[])));
    assert!(headroom(&ContiguousPool::new(8192, &[512])));
    assert!(!headroom(&ContiguousPool::new(8192, &[511])));

    // 1. Fragmented free runs >= 512 (300 + 300 = 600) with largest contiguous 300 < 512:
    //    refused BEFORE `prepare` runs.
    let mut frag = ContiguousPool::new(8_192, &[300, 300]);
    assert_eq!(frag.free_runs(), 600);
    assert_eq!(frag.largest_contiguous_runs(), 300);
    let mut called = false;
    let err = admit_secondary_wide_moe_with_reserve(
        true,
        &mut frag,
        headroom,
        |_| {
            called = true;
            Ok(1u64)
        },
        |p, id| p.release(id),
    )
    .unwrap_err();
    assert!(!called, "fragmented <512 contiguous pool must stop before compile");
    assert!(!left_something(&err));
    assert_eq!(frag.free_runs(), 600);

    // Prepare-ahead must leave the 500-run hole alone even though the next table fits.
    let mut ahead_pool = ContiguousPool::new(8_192, &[500]);
    let err = admit_secondary_wide_moe_with_reserve(
        true,
        &mut ahead_pool,
        headroom,
        |_| -> Result<u64, String> { panic!("prepare-ahead consumed the reserve") },
        |p, id| p.release(id),
    ).unwrap_err();
    assert!(!left_something(&err));
    assert_eq!(ahead_pool.largest_contiguous_runs(), 500);

    // 2. S1 exact case: 600 contiguous runs free before compile, secondary width allocates 432
    //    runs leaving 168 < 512 -> rejected post-admission AND immediately rolled back to 600.
    let mut s1_pool = ContiguousPool::new(8_192, &[600]);
    let err = admit_secondary_wide_moe_with_reserve(
        true,
        &mut s1_pool,
        headroom,
        |p| p.alloc(432),
        |p, id| p.release(id),
    )
    .unwrap_err();
    assert!(!left_something(&err), "clean rollback must not set left_something: {err}");
    assert_eq!(s1_pool.largest_contiguous_runs(), 600);
    assert!(s1_pool.allocs.is_empty());

    // 3. Exact post-admission threshold:
    //    - 944 - 432 = 512 contiguous runs remaining -> ADMITTED (`Ok`).
    //    - 943 - 432 = 511 contiguous runs remaining -> REJECTED & ROLLED BACK to 943.
    //    - Primary width (`optional_secondary = false`) on 600 - 432 = 168 -> ADMITTED (`Ok`).
    let mut exact_ok = ContiguousPool::new(8_192, &[944]);
    let kept_id = admit_secondary_wide_moe_with_reserve(
        true,
        &mut exact_ok,
        headroom,
        |p| p.alloc(432),
        |p, id| p.release(id),
    )
    .expect("post-admission 512 contiguous runs must be admitted");
    assert_eq!(exact_ok.largest_contiguous_runs(), 512);
    exact_ok.release(kept_id).unwrap();

    let mut exact_short = ContiguousPool::new(8_192, &[943]);
    let err = admit_secondary_wide_moe_with_reserve(
        true,
        &mut exact_short,
        headroom,
        |p| p.alloc(432),
        |p, id| p.release(id),
    )
    .expect_err("post-admission 511 contiguous runs must be rejected");
    assert!(!left_something(&err));
    assert_eq!(exact_short.largest_contiguous_runs(), 943);
    assert!(exact_short.allocs.is_empty());

    let mut primary_ok = ContiguousPool::new(8_192, &[600]);
    let primary_id = admit_secondary_wide_moe_with_reserve(
        false,
        &mut primary_ok,
        headroom,
        |p| p.alloc(432),
        |p, id| p.release(id),
    )
    .expect("primary width must not apply optional secondary reserve");
    assert_eq!(primary_ok.largest_contiguous_runs(), 168);
    primary_ok.release(primary_id).unwrap();

    // 4. Multi-block optional secondary width rollback: primary width T=1024 stays resident in
    //    `wide_moe_cache`, while blocks 0 and 1 of secondary width T=512 both succeed (leaving
    //    1,375 and 943 contiguous runs) and are BOTH rolled back completely when block 2 would
    //    drop post-admission contiguous headroom to 511 < 512.
    let guard = SramFlightGuard::new();
    let mut multi_pool = ContiguousPool::new(8_192, &[2_239]);
    let mut wide_cache: PreparedProgramCache<WideMoeCacheKey, u64> = PreparedProgramCache::new(16);
    let make_key = |block_idx: usize, sub_rows: u32| WideMoeCacheKey {
        block_idx,
        sub_rows,
        expert_class: ExpertClass::Reading,
        r_block_in_addr: 0x100,
        r_post_mixer_addr: 0x200,
        r_out_addr: 0x300,
        scratch_addr: 0x400,
    };
    let mut prompts = PreparedProgramCache::new(4);
    prompts.insert_miss(1024u32, 1024, |_| unreachable!());
    prompts.insert_miss(FILE_TAIL_ROWS, 811, |_| unreachable!());
    let primary_k0 = make_key(0, 1024);
    let primary_id0 = multi_pool.alloc(432).unwrap(); // 2,239 -> 1,807 contiguous runs
    wide_cache.insert_miss(primary_k0, primary_id0, |_| unreachable!());

    let mut newly_warmed = Vec::new();
    let mut stopped_at = None;
    for blk in 0..3 {
        let k = make_key(blk, 512);
        match admit_secondary_wide_moe_with_reserve(
            true,
            &mut multi_pool,
            headroom,
            |p| p.alloc(432),
            |p, id| p.release(id),
        ) {
            Ok(id) => {
                wide_cache.insert_miss(k, id, |_| unreachable!());
                newly_warmed.push(k);
            }
            Err(e) => {
                assert!(!left_something(&e));
                stopped_at = Some(blk);
                rollback_optional_width(
                    &mut wide_cache,
                    &newly_warmed,
                    &guard,
                    &mut multi_pool,
                    |p, id| p.release(id),
                )
                .unwrap();
                break;
            }
        }
    }
    assert_eq!(stopped_at, Some(2), "blocks 0 and 1 fit (>=512), block 2 fails at 511");
    assert_eq!(newly_warmed.len(), 2);
    assert!(wide_cache.contains(&primary_k0), "primary width must remain resident");
    assert!(!wide_cache.contains(&make_key(0, 512)), "secondary block 0 must be rolled back");
    assert!(!wide_cache.contains(&make_key(1, 512)), "secondary block 1 must be rolled back");
    assert!(!wide_cache.contains(&make_key(2, 512)), "secondary block 2 must not be resident");
    let mut returned = Vec::new();
    rollback_optional_width(&mut prompts, &[FILE_TAIL_ROWS], &guard, &mut returned,
        |pages, n| { pages.push(n); Ok(()) }).unwrap();
    assert!(prompts.contains(&1024));
    assert!(!prompts.contains(&FILE_TAIL_ROWS));
    assert_eq!(returned, [811]);
    assert_eq!(multi_pool.largest_contiguous_runs(), 1_807);

    // 5. Failed release during post-admission rollback marks `left_something` so caller aborts.
    let mut dirty_pool = ContiguousPool::new(8_192, &[600]);
    dirty_pool.fail_release_id = Some(1);
    let dirty_err = admit_secondary_wide_moe_with_reserve(
        true,
        &mut dirty_pool,
        headroom,
        |p| p.alloc(432),
        |p, id| p.release(id),
    )
    .expect_err("post-admission reserve failure with failed release must error");
    assert!(left_something(&dirty_err), "failed rollback must mark left_something: {dirty_err}");
}

#[test]
fn new_short_read_releases_only_unpinned_short_reads_of_other_widths() {
    use ExpertClass::{Reading, Writing};
    let key = |sub_rows, expert_class| WideMoeCacheKey {
        block_idx: 0, sub_rows, expert_class,
        r_block_in_addr: 0x1000, r_post_mixer_addr: 0x2000, r_out_addr: 0x3000, scratch_addr: 0x4000,
    };
    let stay = [
        key(1024, Reading), key(FILE_TAIL_ROWS, Reading), key(4, Writing),
        key(15, Reading), key(13, Reading), key(32, Reading),
    ];
    let stale = key(16, Reading);
    let mut cache = PreparedProgramCache::new(stay.len() + 1);
    for k in stay.into_iter().chain([stale]) {
        cache.insert_miss(k, k.sub_rows, |_| unreachable!());
    }
    assert_eq!(cache.pin(key(13, Reading)), 1);
    let mut freed = Vec::new();
    let count = release_other_transient_reads(
        &mut cache, 15, 1024, FILE_TAIL_ROWS, &SramFlightGuard::new(), &mut freed,
        |log, rows| { log.push(rows); Ok(()) },
    ).unwrap();
    assert_eq!(count, 1);
    assert_eq!(freed, [16]);
    assert!(stay.iter().all(|k| cache.contains(k)));
    assert!(!cache.contains(&stale));
    assert_eq!(cache.stats().evictions, 0);
}

#[cfg(all(test, feature = "rapid-stage"))]
#[test]
fn rapid_uncached_wide_moe_retry_discards_failed_attempt_and_preserves_distinct_launches() {
    use super::super::window_fit::try_single_or_flush_with_tables;
    use crate::engine::multi_card::sram_guard::SramFlightGuard;
    use g2cf_exec::arena::Arena;
    use g2cf_exec::packets::dag::{EdmaTransfer, Node, Operation};
    use g2cf_exec::packets::PacketError;
    use g2cf_exec::tpc::Element;

    struct SimSession {
        guard: SramFlightGuard,
        free_pages: usize,
        reclaimable: usize,
    }

    let make_dag = || {
        let a = Arena::hbm(0x1001_6000_8000_0000, 4096).unwrap().backing().subspan(0, 128).unwrap();
        let b = Arena::hbm(0x1001_6000_8000_1000, 4096).unwrap().backing().subspan(0, 128).unwrap();
        vec![Node {
            op: Operation::Edma(EdmaTransfer::linear(a, b, 128, Element::Bf16).unwrap()),
            after: vec![],
        }]
    };

    let run_uncached_launch = |sim: &mut SimSession| -> usize {
        let mut attempts = 0usize;
        let mut rapid_recorded = BTreeMap::new();
        let built = try_single_or_flush_with_tables(
            sim,
            |s| &s.guard,
            |s| s.free_pages,
            |_| (0, 0),
            |s| {
                attempts += 1;
                compile_wide_moe_attempt(&mut rapid_recorded, || {
                    // Group 0 binds replacement target + stock kernel and issues a DAG.
                    let _ = rapid::bound_kernel("changed.o");
                    let _ = rapid::bound_kernel("stock.o");
                    let _ = rapid::issue(make_dag())?;
                    if s.free_pages < 600 {
                        // Group 1 binds replacement target, issues its DAG, then runs out of command pages.
                        let _ = rapid::bound_kernel("changed.o");
                        let _ = rapid::issue(make_dag())?;
                        return Err(format!("WideMoe blk 0 T=1024 p=1/2: {}", PacketError::CommandSpace));
                    }
                    let _ = rapid::bound_kernel("changed.o");
                    let _ = rapid::issue(make_dag())?;
                    s.free_pages -= 600;
                    Ok(2usize)
                })
            },
            |s, _| {
                if s.reclaimable == 0 {
                    return Ok(false);
                }
                s.free_pages += s.reclaimable;
                s.reclaimable = 0;
                Ok(true)
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(built, 2);
        rapid::note_uncached_kernels(&rapid_recorded);
        attempts
    };

    let pin = [7u8; 48];

    // 1. First-try success (ample command pages on attempt 1).
    rapid::install_test_target("changed.o", pin, true);
    let mut clean_sim = SimSession {
        guard: SramFlightGuard::new(),
        free_pages: 2048,
        reclaimable: 0,
    };
    assert_eq!(run_uncached_launch(&mut clean_sim), 1);
    let clean_trace = rapid::finish_sample0();
    assert_eq!(clean_trace.binds, 2);
    assert_eq!(clean_trace.targets, BTreeMap::from([("changed.o".to_owned(), (2, pin))]));
    assert_eq!(
        clean_trace.seen,
        BTreeMap::from([("changed.o".to_owned(), 2), ("stock.o".to_owned(), 1)])
    );
    assert_eq!((clean_trace.graphs, clean_trace.nodes), (2, 2));

    // 2. Forced retry after partial target bindings + partial `rapid::issue` on attempt 1.
    rapid::install_test_target("changed.o", pin, true);
    let mut retry_sim = SimSession {
        guard: SramFlightGuard::new(),
        free_pages: 300,
        reclaimable: 800,
    };
    assert_eq!(run_uncached_launch(&mut retry_sim), 2);
    let retry_trace = rapid::finish_sample0();
    assert_eq!(retry_trace.binds, clean_trace.binds);
    assert_eq!(retry_trace.targets, clean_trace.targets);
    assert_eq!(retry_trace.seen, clean_trace.seen);
    assert_eq!(
        (retry_trace.graphs, retry_trace.nodes, retry_trace.moved),
        (clean_trace.graphs, clean_trace.nodes, clean_trace.moved)
    );
    assert_eq!(
        retry_trace.signature(1024, 32_768),
        clean_trace.signature(1024, 32_768),
        "forced retry must produce the exact sample-zero signature of a first-try success"
    );

    // 3. Distinct real uncached launches in sample zero are preserved (not deduplicated),
    //    even when the first launch required a retry.
    rapid::install_test_target("changed.o", pin, true);
    let mut two_sim = SimSession {
        guard: SramFlightGuard::new(),
        free_pages: 300,
        reclaimable: 1500,
    };
    assert_eq!(run_uncached_launch(&mut two_sim), 2);
    assert_eq!(run_uncached_launch(&mut two_sim), 1);
    let two_trace = rapid::finish_sample0();
    assert_eq!(two_trace.binds, 4);
    assert_eq!(two_trace.targets, BTreeMap::from([("changed.o".to_owned(), (4, pin))]));
    assert_eq!(
        two_trace.seen,
        BTreeMap::from([("changed.o".to_owned(), 4), ("stock.o".to_owned(), 2)])
    );
    assert_eq!((two_trace.graphs, two_trace.nodes), (4, 4));
    assert_ne!(
        two_trace.signature(1024, 32_768),
        clean_trace.signature(1024, 32_768),
        "distinct real uncached launches must alter counts and signature"
    );

    // Warm samples after `finish_sample0()` do not add further sample-zero bindings.
    assert_eq!(run_uncached_launch(&mut two_sim), 1);
    let after_warm = rapid::finish_sample0();
    assert_eq!(after_warm.binds, two_trace.binds);
    assert_eq!(after_warm.targets, two_trace.targets);
    assert_eq!(after_warm.seen, two_trace.seen);
}
