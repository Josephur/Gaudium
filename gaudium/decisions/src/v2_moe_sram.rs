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

/// Automatic dispatch is limited to the full wide reading tile in a qualified dual-width plan.
/// The caller supplies eligibility from the load and operation, and verified controller flags.
/// A positive result still requires the per-block layout and route-space checks.
#[inline]
pub const fn v2_moe_auto_wide_read(
    eligible: bool, rows: u32, slot_rows: u32, caps0: u32, caps1: u32,
) -> bool {
    eligible && rows == 4096 && slot_rows == 64 && v2_moe_pair_supports_compact(caps0, caps1, slot_rows)
}

#[test]
fn automatic_wide_reads_need_the_measured_geometry_and_both_controllers() {
    let caps = V2_CAP_SRAM_B_AND_PITCHES | V2_CAP_ROWS_128;
    assert!(v2_moe_auto_wide_read(true, 4096, 64, caps, caps));
    assert!(!v2_moe_auto_wide_read(false, 4096, 64, caps, caps));
    for (t, h) in [(0, 64), (1024, 32), (1024, 64), (2048, 64), (4095, 64), (4096, 32), (4097, 64)] {
        assert!(!v2_moe_auto_wide_read(true, t, h, caps, caps));
    }
    for bit in [11, 12, 14] {
        assert!(!v2_moe_auto_wide_read(true, 4096, 64, caps, caps ^ (1 << bit)));
        assert!(!v2_moe_auto_wide_read(true, 4096, 64, caps ^ (1 << bit), caps));
    }
}

/// A 1K H32 tile can reuse its reservation for a routed H64 read only if the
/// complete staged or chained schedule fits the original scratch.
#[inline]
pub const fn v2_moe_narrow_fits(
    rows: u32, planned: u32, routed: u32, need: u64, available: u64,
) -> bool {
    rows == 1024 && planned == 32 && routed == 64 && need > 0 && need <= available
}

#[test]
fn narrow_read_checks_the_original_capacity_at_the_boundary() {
    for need in [1, 2_151_267_840, u64::MAX] {
        assert!(v2_moe_narrow_fits(1024, 32, 64, need, need));
        assert!(!v2_moe_narrow_fits(1024, 32, 64, need, need - 1));
    }
    for (n, a, b) in [(512, 32, 64), (1024, 64, 64), (1024, 32, 32), (4096, 32, 64)] {
        assert!(!v2_moe_narrow_fits(n, a, b, 1, u64::MAX));
    }
    assert!(!v2_moe_narrow_fits(1024, 32, 64, 0, u64::MAX));
}
