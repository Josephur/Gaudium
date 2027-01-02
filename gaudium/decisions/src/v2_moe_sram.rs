//! V2 FP8-143 `SRAM-B` bank bounds, controller-pair capability gating, 2-row route-word encoding,
//! and Compact Mode 3 run-table chunking.

/// Capability bit indices in `g2cf_proto::mme_indirect` (`CAP_COMPACT_SRAM_B = 1 << 11`,
/// `CAP_COMPACT_PITCHES = 1 << 12`, `CAP_COMPACT_ROWS_128 = 1 << 14`).
const V2_CAP_SRAM_B_AND_PITCHES: u32 = (1 << 11) | (1 << 12);
const V2_CAP_ROWS_128: u32 = 1 << 14;

/// May a secondary prompt keep a built expert program? The caller holds the
/// session lock and supplies the actual free pages and largest table extent
/// after binding. A session without a Compact table needs no run reserve.
#[inline]
pub const fn v2_moe_secondary_fits(
    free: u64, pages: u64, total_runs: u64, extent: u64, runs: u64,
) -> bool {
    free >= pages && extent <= total_runs && (total_runs == 0 || extent >= runs)
}

#[test]
fn secondary_experts_must_leave_both_reserves_after_binding() {
    assert!(v2_moe_secondary_fits(512, 512, 2048, 512, 512));
    assert!(!v2_moe_secondary_fits(511, 512, 2048, 512, 512));
    assert!(!v2_moe_secondary_fits(512, 512, 2048, 511, 512));
    assert!(!v2_moe_secondary_fits(u64::MAX, 0, 511, 512, 512));
    assert!(v2_moe_secondary_fits(0, 0, 0, 0, 512));
    assert!(!v2_moe_secondary_fits(0, 1, 0, 0, 512));
}

/// Whether **both** MME controllers (`caps0`, `caps1`) advertise the V2 FP8-143 `SRAM-B`
/// `CompactTrain::fp32_with_layout` capabilities (`CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES`,
/// plus `CAP_COMPACT_ROWS_128` whenever `slot_rows > 32` -> `2 * slot_rows == 128`).
#[inline]
pub const fn v2_moe_pair_supports_compact(caps0: u32, caps1: u32, slot_rows: u32) -> bool {
    if slot_rows == 0 || slot_rows > 64 {
        return false;
    }
    let mut req = V2_CAP_SRAM_B_AND_PITCHES;
    if slot_rows > 32 {
        req |= V2_CAP_ROWS_128;
    }
    ((caps0 & caps1) & req) == req
}

/// Whether two equal V2 `SRAM-B` weight banks of `bank_bytes` fit disjointly and 256-byte aligned
/// inside `[0, arena_bytes)` while leaving `[sram_bytes - scal_barrier, sram_bytes)` untouched for SCAL.
/// Returns `None` on 64-bit sum overflow.
#[inline]
pub fn v2_moe_sram_banks_fit(
    sram_bytes: u64,
    scal_barrier: u64,
    arena_bytes: u64,
    bank_bytes: u64,
) -> Option<bool> {
    let two_banks = bank_bytes.checked_add(bank_bytes)?;
    let with_barrier = arena_bytes.checked_add(scal_barrier)?;
    Some(
        bank_bytes > 0
            && bank_bytes % 256 == 0
            && two_banks <= arena_bytes
            && with_barrier <= sram_bytes,
    )
}

/// Encodes one V2 FP8-143 2-row-split `CompactTrain` route word for a slot holding `used` logical
/// tokens (`0..=slot_rows`) mapped to bank expert index `bank_slot` (`0..w_exp`). Empty slots
/// (`used == 0`) encode strictly as `0` (`MME_CMD_NULL_DESC_BIT` skip).
#[inline]
pub fn v2_moe_route_word(used: u32, slot_rows: u32, bank_slot: u32, w_exp: u32) -> Option<u32> {
    if slot_rows == 0
        || slot_rows > 64
        || used > slot_rows
        || w_exp == 0
        || w_exp > 6
        || bank_slot >= w_exp
    {
        return None;
    }
    if used == 0 {
        return Some(0);
    }
    Some(((2 * used) << 16) | bank_slot)
}

/// Outputs of one group of exact `w2` corrections, and the fewest a grouped pair of records covers.
pub const V2_W2_GROUP_OUTPUTS: u32 = 128;
pub const V2_W2_PAIR_MIN_ROWS: u32 = 16;

/// Position of an activation in a row of `tiles` tiles: lane `lane` of quarter `q` of tile `ti`.
#[inline]
pub fn v2_w2_activation(ti: u32, q: u32, lane: u32, tiles: u32) -> Option<u32> {
    if ti >= tiles || q >= 4 || lane >= 64 || tiles > V2_W2_MAX_TILES {
        return None;
    }
    Some(256 * ti + 64 * q + lane)
}

/// Tiles of 256 activations whose positions all fit a signed 32-bit word.
const V2_W2_MAX_TILES: u32 = (i32::MAX as u32) / 256;

/// First word of a grouped pair, as its bits: `!lane`, negative as a signed word.
#[inline]
pub fn v2_w2_pair_tag(lane: u32) -> Option<u32> {
    (lane < 64).then(|| u32::MAX - lane)
}

/// Records the kernel reads of a group of `count` in a table of `records`, when a pair takes the place
/// of `rows` of them: the pair and the other `count - rows`. The `rows - 2` records behind them are
/// padding. `None` keeps the single entries.
#[inline]
pub fn v2_w2_pair_read(start: u32, count: u32, records: u32, rows: u32) -> Option<u32> {
    if rows < V2_W2_PAIR_MIN_ROWS || rows > V2_W2_GROUP_OUTPUTS || rows > count {
        return None;
    }
    if records > i32::MAX as u32 || count > records || start > records - count {
        return None;
    }
    Some(count - rows + 2)
}

/// What `v2_comb_2row_gaudi2.c` reads of a group of `count` records from `start` whose first record has
/// the words `first` and `active` (bits of words 0 and 3): all of them behind a single entry, `active`
/// of them behind a pair. `None` for a group it must not be given.
#[inline]
pub fn v2_w2_group_read(start: u32, count: u32, records: u32, first: u32, active: u32) -> Option<u32> {
    if count == 0 || records > i32::MAX as u32 || count > records || start > records - count {
        return None;
    }
    if first < V2_W2_GROUP_OUTPUTS {
        return Some(count);
    }
    (first > u32::MAX - 64 && active >= 2 && active <= count).then_some(active)
}

/// Largest positive number of V2 waves (`w1 + w2`) that fit in one `PreparedDag` Compact Mode 3
/// run table of `max_runs` entries alongside `passthrough_runs` stock passthrough intervals.
#[inline]
pub fn v2_moe_max_waves_per_dag(
    runs_per_wave: u32,
    passthrough_runs: u32,
    max_runs: u32,
) -> Option<u32> {
    if runs_per_wave == 0 || max_runs <= passthrough_runs {
        return None;
    }
    let room = max_runs - passthrough_runs;
    if room < runs_per_wave {
        return None;
    }
    Some(room / runs_per_wave)
}

/// Total routed words consumed by `waves` V2 waves (`w1` followed by `w2`), with `w_exp` slots per
/// wave and `(w1_cols, w2_cols)` column tiles per projection.
#[inline]
pub fn v2_moe_chunk_route_words(
    waves: u32,
    w_exp: u32,
    w1_cols: u32,
    w2_cols: u32,
) -> Option<u32> {
    let w1_step = u64::from(w_exp) * u64::from(w1_cols);
    let w2_step = u64::from(w_exp) * u64::from(w2_cols);
    let all_w1 = u64::from(waves).checked_mul(w1_step)?;
    let all_w2 = u64::from(waves).checked_mul(w2_step)?;
    let total = all_w1.checked_add(all_w2)?;
    u32::try_from(total).ok()
}

/// Word offset of wave `wave` (`0..waves`) for `w1` (`is_w2 == false`) or `w2` (`is_w2 == true`)
/// behind `before_plain` stock passthrough MME descriptors.
#[inline]
pub fn v2_moe_wave_route_off(
    before_plain: u32,
    wave: u32,
    waves: u32,
    w_exp: u32,
    w1_cols: u32,
    w2_cols: u32,
    is_w2: bool,
) -> Option<u32> {
    if wave >= waves {
        return None;
    }
    let w1_step = u64::from(w_exp) * u64::from(w1_cols);
    let all_w1 = u64::from(waves).checked_mul(w1_step)?;
    if !is_w2 {
        let rel = u64::from(wave).checked_mul(w1_step)?;
        let off = u64::from(before_plain).checked_add(rel)?;
        return u32::try_from(off).ok();
    }
    let w2_step = u64::from(w_exp) * u64::from(w2_cols);
    let w2_base = u64::from(before_plain).checked_add(all_w1)?;
    let rel = u64::from(wave).checked_mul(w2_step)?;
    let off = w2_base.checked_add(rel)?;
    u32::try_from(off).ok()
}

/// Largest positive wave count `c_waves <= max_c_waves` whose per-chunk 4-byte route words
/// (`c_waves * words_per_wave`) form an exact multiple of 32 words (128-byte eDMA cache line).
#[inline]
pub const fn v2_moe_staged_chunk_waves(max_c_waves: u32, words_per_wave: u32) -> Option<u32> {
    if words_per_wave == 0 {
        return None;
    }
    let step = if words_per_wave % 32 == 0 {
        1
    } else if words_per_wave % 16 == 0 {
        2
    } else if words_per_wave % 8 == 0 {
        4
    } else if words_per_wave % 4 == 0 {
        8
    } else if words_per_wave % 2 == 0 {
        16
    } else {
        32
    };
    if max_c_waves < step {
        return None;
    }
    Some((max_c_waves / step) * step)
}

/// 128-byte-aligned eDMA transfer length in bytes covering `chunk_words` (`1..=max_chunk_words`)
/// inside an active route window of `max_chunk_words` words (`max_chunk_words % 32 == 0`).
#[inline]
pub fn v2_moe_staged_copy_bytes(chunk_words: u32, max_chunk_words: u32) -> Option<u32> {
    if chunk_words == 0 || chunk_words > max_chunk_words || max_chunk_words % 32 != 0 {
        return None;
    }
    let rem = chunk_words % 32;
    let aligned_words = if rem == 0 {
        u64::from(chunk_words)
    } else {
        u64::from(chunk_words) + u64::from(32 - rem)
    };
    let bytes = aligned_words.checked_mul(4)?;
    u32::try_from(bytes).ok()
}
