//! Proved V2 MoE `SRAM-B` bank bounds, 2-row FP8 route words, and run-table chunking from `rt/src/safety/v2_moe_sram.rt`.
use super::{yes_no, Num};

/// Whether a built secondary program leaves both actual reserves intact.
#[inline]
pub fn secondary_fits(free: u64, pages: u64, total: u64, extent: u64, runs: u64) -> bool {
    unsafe { gr_v2_moe_secondary_fits(free, pages, total, extent, runs) == 1 }
}

extern "C" {
    fn gr_v2_moe_pair_supports_compact(caps0: u64, caps1: u64, slot_rows: u64) -> u8;
    fn gr_v2_moe_secondary_fits(
        free: u64, pages: u64, total: u64, extent: u64, runs: u64,
    ) -> u8;
    fn gr_v2_moe_sram_banks_fit(
        sram_bytes: u64,
        scal_barrier: u64,
        arena_bytes: u64,
        bank_bytes: u64,
    ) -> u8;
    fn gr_v2_moe_route_word(used: u64, slot_rows: u64, bank_slot: u64, w_exp: u64) -> Num;
    fn gr_v2_w2_activation(ti: u64, q: u64, lane: u64, tiles: u64) -> Num;
    fn gr_v2_w2_pair_tag(lane: u64) -> Num;
    fn gr_v2_w2_pair_read(start: u64, count: u64, records: u64, rows: u64) -> Num;
    fn gr_v2_w2_group_read(start: u64, count: u64, records: u64, first: u64, active: u64) -> Num;
    fn gr_v2_moe_max_waves_per_dag(
        runs_per_wave: u64,
        passthrough_runs: u64,
        max_runs: u64,
    ) -> Num;
    fn gr_v2_moe_chunk_route_words(
        waves: u64,
        w_exp: u64,
        w1_cols: u64,
        w2_cols: u64,
    ) -> Num;
    fn gr_v2_moe_wave_route_off(
        before_plain: u64,
        wave: u64,
        waves: u64,
        w_exp: u64,
        w1_cols: u64,
        w2_cols: u64,
        is_w2: bool,
    ) -> Num;
    fn gr_v2_moe_staged_chunk_waves(max_c_waves: u64, words_per_wave: u64) -> Num;
    fn gr_v2_moe_staged_copy_bytes(chunk_words: u64, max_chunk_words: u64) -> Num;
}

// SAFETY, for every call of this file: the Rattle library takes plain integer values, keeps no state, and never panics.

/// Whether **both** MME controllers (`caps0`, `caps1`) advertise the V2 FP8-143 `SRAM-B`
/// `CompactTrain::fp32_with_layout` capabilities (`CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES`,
/// plus `CAP_COMPACT_ROWS_128` whenever `slot_rows > 32`).
#[inline]
pub fn pair_supports_compact(caps0: u32, caps1: u32, slot_rows: u32) -> bool {
    unsafe {
        gr_v2_moe_pair_supports_compact(u64::from(caps0), u64::from(caps1), u64::from(slot_rows))
            == 1
    }
}

/// Whether two equal V2 `SRAM-B` banks of `bank_bytes` fit disjointly and 256-byte aligned inside `arena_bytes`
/// while preserving `scal_barrier` at the top of `sram_bytes`.
#[inline]
pub fn sram_banks_fit(
    sram_bytes: u64,
    scal_barrier: u64,
    arena_bytes: u64,
    bank_bytes: u64,
) -> Option<bool> {
    yes_no(unsafe { gr_v2_moe_sram_banks_fit(sram_bytes, scal_barrier, arena_bytes, bank_bytes) })
}

/// Encodes one V2 FP8-143 2-row-split `CompactTrain` route word (`0` when `used == 0`, else `((2 * used) << 16) | bank_slot`).
#[inline]
pub fn route_word(used: u32, slot_rows: u32, bank_slot: u32, w_exp: u32) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_route_word(
            u64::from(used),
            u64::from(slot_rows),
            u64::from(bank_slot),
            u64::from(w_exp),
        )
    }
    .get()?;
    u32::try_from(v).ok()
}

/// Position of an activation in a row of `tiles` tiles, for the exact `w2` corrections.
#[inline]
pub fn w2_activation(ti: u32, q: u32, lane: u32, tiles: u32) -> Option<u32> {
    let v = unsafe { gr_v2_w2_activation(ti.into(), q.into(), lane.into(), tiles.into()) }.get()?;
    u32::try_from(v).ok()
}

/// Bits of the first word of a grouped pair of exact `w2` corrections.
#[inline]
pub fn w2_pair_tag(lane: u32) -> Option<u32> {
    u32::try_from(unsafe { gr_v2_w2_pair_tag(lane.into()) }.get()?).ok()
}

/// Records read of a group when a pair replaces `rows` of its `count`.
#[inline]
pub fn w2_pair_read(start: u32, count: u32, records: u32, rows: u32) -> Option<u32> {
    let v = unsafe { gr_v2_w2_pair_read(start.into(), count.into(), records.into(), rows.into()) }.get()?;
    u32::try_from(v).ok()
}

/// Records the combine kernel reads of a group, from the first words of its table.
#[inline]
pub fn w2_group_read(start: u32, count: u32, records: u32, first: u32, active: u32) -> Option<u32> {
    let v = unsafe { gr_v2_w2_group_read(start.into(), count.into(), records.into(), first.into(), active.into()) }.get()?;
    u32::try_from(v).ok()
}

/// Maximum positive number of V2 waves (`w1 + w2`) that fit in one `PreparedDag` Compact Mode 3 run table of `max_runs`
/// entries alongside `passthrough_runs` stock passthrough intervals.
#[inline]
pub fn max_waves_per_dag(runs_per_wave: u32, passthrough_runs: u32, max_runs: u32) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_max_waves_per_dag(
            u64::from(runs_per_wave),
            u64::from(passthrough_runs),
            u64::from(max_runs),
        )
    }
    .get()?;
    u32::try_from(v).ok()
}

/// Total routed words consumed by `waves` V2 waves (`w1` followed by `w2`).
#[inline]
pub fn chunk_route_words(waves: u32, w_exp: u32, w1_cols: u32, w2_cols: u32) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_chunk_route_words(
            u64::from(waves),
            u64::from(w_exp),
            u64::from(w1_cols),
            u64::from(w2_cols),
        )
    }
    .get()?;
    u32::try_from(v).ok()
}

/// Word offset of wave `wave` (`0..waves`) for `w1` (`is_w2 == false`) or `w2` (`is_w2 == true`) behind `before_plain`
/// stock passthrough MME descriptors.
#[inline]
pub fn wave_route_off(
    before_plain: u32,
    wave: u32,
    waves: u32,
    w_exp: u32,
    w1_cols: u32,
    w2_cols: u32,
    is_w2: bool,
) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_wave_route_off(
            u64::from(before_plain),
            u64::from(wave),
            u64::from(waves),
            u64::from(w_exp),
            u64::from(w1_cols),
            u64::from(w2_cols),
            is_w2,
        )
    }
    .get()?;
    u32::try_from(v).ok()
}

/// Largest positive wave count `c_waves <= max_c_waves` whose per-chunk 4-byte route words
/// (`c_waves * words_per_wave`) form an exact multiple of 32 words (128-byte eDMA cache line).
#[inline]
pub fn staged_chunk_waves(max_c_waves: u32, words_per_wave: u32) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_staged_chunk_waves(u64::from(max_c_waves), u64::from(words_per_wave))
    }
    .get()?;
    u32::try_from(v).ok()
}

/// 128-byte-aligned eDMA transfer length in bytes covering `chunk_words` (`1..=max_chunk_words`)
/// inside an active route window of `max_chunk_words` words (`max_chunk_words % 32 == 0`).
#[inline]
pub fn staged_copy_bytes(chunk_words: u32, max_chunk_words: u32) -> Option<u32> {
    let v = unsafe {
        gr_v2_moe_staged_copy_bytes(u64::from(chunk_words), u64::from(max_chunk_words))
    }
    .get()?;
    u32::try_from(v).ok()
}
