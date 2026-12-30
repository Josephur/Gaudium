//! Transient SRAM arena bounds and disjoint buffer carving for NemoChonk prefill phases.

/// One aligned slice carved inside the transient SRAM arena (`[offset..offset + bytes)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramSlice {
    pub offset: u64,
    pub bytes: u64,
}

/// GDP mixer BF16 panel-A SRAM placement (`h_mix` and `s_core`) within a single GDP DAG.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdpPanelSramPlan {
    pub h_mix: Option<SramSlice>,
    pub core: Option<SramSlice>,
    pub used_bytes: u64,
}

/// Round `bytes` up to a multiple of `align`, returning `None` if `align == 0` or on overflow.
// TODO(proof #1217): if Some(n), then align > 0, n >= bytes, n % align == 0, and n - bytes < align.
#[inline]
pub fn sram_align_up(bytes: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return None;
    }
    let rem = bytes % align;
    if rem == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(align - rem)
    }
}

/// Whether `rows` is an MME panel height whose A operand may be read from Gaudi 2 SRAM.
// TODO(proof #1217): true iff rows is in {256, 512, 1024} (matches g2cf-mme-desc sram_panel_rows).
#[inline]
pub const fn sram_panel_rows_ok(rows: u32) -> bool {
    matches!(rows, 256 | 512 | 1024)
}

/// Usable transient SRAM bytes starting at `base` strictly below the SCAL barrier
/// (`sram_base + usable_cap`), aligned down to `align`. Returns `0` if `base` is misaligned,
/// outside `[sram_base..sram_base + usable_cap)`, or `align == 0`.
// TODO(proof #1217): if return value n > 0, then align > 0, base % align == 0, n % align == 0,
// base >= sram_base, base + n <= base + bytes, and base + n <= sram_base + usable_cap.
#[inline]
pub fn sram_usable_below_barrier(
    base: u64,
    bytes: u64,
    sram_base: u64,
    usable_cap: u64,
    align: u64,
) -> u64 {
    if align == 0 || bytes == 0 || base % align != 0 || base < sram_base {
        return 0;
    }
    let Some(limit) = sram_base.checked_add(usable_cap) else {
        return 0;
    };
    if base >= limit {
        return 0;
    }
    let avail = bytes.min(limit - base);
    (avail / align) * align
}

/// Carve one `align`-aligned slice of `bytes` starting at or after `cursor` inside `[0..capacity)`.
/// Returns `Some((slice, next_cursor))` if it fits without overflow, else `None`.
// TODO(proof #1217): if Some((s, next)), then s.bytes == bytes > 0, s.offset >= cursor,
// s.offset % align == 0, s.offset + s.bytes <= next <= capacity, and next % align == 0.
#[inline]
pub fn sram_carve(cursor: u64, capacity: u64, align: u64, bytes: u64) -> Option<(SramSlice, u64)> {
    if align == 0 || bytes == 0 {
        return None;
    }
    let start = sram_align_up(cursor, align)?;
    let span = sram_align_up(bytes, align)?;
    let next = start.checked_add(span)?;
    if next > capacity {
        return None;
    }
    Some((SramSlice { offset: start, bytes }, next))
}

/// Plan disjoint transient SRAM slices for GDP mixer BF16 A panels (`h_mix` first by traffic, then
/// `s_core`) inside one single-DAG GDP mixer chunk. Buffers that are ineligible or do not fit stay
/// in HBM (`None`).
// TODO(proof #1217): returned slices are non-empty, align-aligned, pairwise disjoint, inside
// [0..used_bytes) <= capacity, and never placed unless bf16_proj && sram_panel_rows_ok(rows).
pub fn gdp_panel_sram_plan(
    capacity: u64,
    align: u64,
    rows: u32,
    dim: u32,
    out_dim: u32,
    bf16_proj: bool,
    h_mix_ready: bool,
    all_equal_waves: bool,
) -> GdpPanelSramPlan {
    if !bf16_proj || !sram_panel_rows_ok(rows) || align == 0 || capacity == 0 {
        return GdpPanelSramPlan::default();
    }
    let mut cursor = 0u64;
    let mut h_mix = None;
    let mut core = None;

    if !h_mix_ready {
        if let Some(bytes) = u64::from(rows)
            .checked_mul(u64::from(dim))
            .and_then(|v| v.checked_mul(2))
        {
            if let Some((slice, next)) = sram_carve(cursor, capacity, align, bytes) {
                h_mix = Some(slice);
                cursor = next;
            }
        }
    }
    if all_equal_waves {
        if let Some(bytes) = u64::from(rows)
            .checked_mul(u64::from(out_dim))
            .and_then(|v| v.checked_mul(2))
        {
            if let Some((slice, next)) = sram_carve(cursor, capacity, align, bytes) {
                core = Some(slice);
                cursor = next;
            }
        }
    }
    GdpPanelSramPlan { h_mix, core, used_bytes: cursor }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: u64 = 128;
    const SRAM_BASE: u64 = 0x1000_0000_0000;
    const ARENA_46M: u64 = 46 << 20;

    #[test]
    fn align_up_handles_edges_and_overflow() {
        assert_eq!(sram_align_up(0, 0), None);
        assert_eq!(sram_align_up(0, LINE), Some(0));
        assert_eq!(sram_align_up(1, LINE), Some(LINE));
        assert_eq!(sram_align_up(LINE, LINE), Some(LINE));
        assert_eq!(sram_align_up(LINE + 1, LINE), Some(2 * LINE));
        assert_eq!(sram_align_up(u64::MAX, LINE), None);
    }

    #[test]
    fn usable_below_barrier_clips_and_rejects_bad_spans() {
        assert_eq!(sram_usable_below_barrier(SRAM_BASE, ARENA_46M, SRAM_BASE, ARENA_46M, LINE), ARENA_46M);
        // A 48 MiB candidate span is clipped strictly below the 46 MiB SCAL barrier.
        assert_eq!(sram_usable_below_barrier(SRAM_BASE, 48 << 20, SRAM_BASE, ARENA_46M, LINE), ARENA_46M);
        // Misaligned, below SRAM, at/past barrier, or zero-size spans return 0.
        assert_eq!(sram_usable_below_barrier(SRAM_BASE + 64, ARENA_46M, SRAM_BASE, ARENA_46M, LINE), 0);
        assert_eq!(sram_usable_below_barrier(SRAM_BASE - LINE, ARENA_46M, SRAM_BASE, ARENA_46M, LINE), 0);
        assert_eq!(sram_usable_below_barrier(SRAM_BASE + ARENA_46M, 2 << 20, SRAM_BASE, ARENA_46M, LINE), 0);
        assert_eq!(sram_usable_below_barrier(SRAM_BASE, 0, SRAM_BASE, ARENA_46M, LINE), 0);
        assert_eq!(sram_usable_below_barrier(SRAM_BASE, ARENA_46M, SRAM_BASE, ARENA_46M, 0), 0);
    }

    #[test]
    fn gdp_panel_plan_fits_nano_and_flash_disjointly() {
        // Nano: T=1024, d=3072, out_dim=1536 -> 6 MiB + 3 MiB = 9 MiB.
        let nano = gdp_panel_sram_plan(ARENA_46M, LINE, 1024, 3072, 1536, true, false, true);
        let h = nano.h_mix.expect("Nano h_mix fits");
        let c = nano.core.expect("Nano core fits");
        assert_eq!(h, SramSlice { offset: 0, bytes: 6 << 20 });
        assert_eq!(c, SramSlice { offset: 6 << 20, bytes: 3 << 20 });
        assert_eq!(nano.used_bytes, 9 << 20);
        assert!(h.offset + h.bytes <= c.offset);
        assert!(c.offset + c.bytes <= nano.used_bytes && nano.used_bytes <= ARENA_46M);

        // Flash: T=1024, d=5632, out_dim=2560 -> 11 MiB + 5 MiB = 16 MiB.
        let flash = gdp_panel_sram_plan(ARENA_46M, LINE, 1024, 5632, 2560, true, false, true);
        assert_eq!(flash.h_mix, Some(SramSlice { offset: 0, bytes: 11 << 20 }));
        assert_eq!(flash.core, Some(SramSlice { offset: 11 << 20, bytes: 5 << 20 }));
        assert_eq!(flash.used_bytes, 16 << 20);
    }

    #[test]
    fn gdp_panel_plan_respects_gates_and_tight_capacity() {
        // Ineligible row counts (64, 768, 2048) and non-BF16 projections place nothing in SRAM.
        for bad_rows in [0, 32, 64, 128, 384, 768, 2048, 4096] {
            let p = gdp_panel_sram_plan(ARENA_46M, LINE, bad_rows, 3072, 1536, true, false, true);
            assert_eq!(p, GdpPanelSramPlan::default());
        }
        assert_eq!(
            gdp_panel_sram_plan(ARENA_46M, LINE, 1024, 3072, 1536, false, false, true),
            GdpPanelSramPlan::default()
        );
        // Precomputed HBM h_mix skips h_mix and still places core when waves are equal.
        let ready = gdp_panel_sram_plan(ARENA_46M, LINE, 1024, 3072, 1536, true, true, true);
        assert_eq!(ready.h_mix, None);
        assert_eq!(ready.core, Some(SramSlice { offset: 0, bytes: 3 << 20 }));
        // Unequal waves skip core (multi-DAG boundary) and keep h_mix in SRAM.
        let unequal = gdp_panel_sram_plan(ARENA_46M, LINE, 512, 3072, 1536, true, false, false);
        assert_eq!(unequal.h_mix, Some(SramSlice { offset: 0, bytes: 3 << 20 }));
        assert_eq!(unequal.core, None);
        // Tight capacity (8 MiB) places higher-traffic h_mix (6 MiB) and falls back core (3 MiB) to HBM.
        let tight = gdp_panel_sram_plan(8 << 20, LINE, 1024, 3072, 1536, true, false, true);
        assert_eq!(tight.h_mix, Some(SramSlice { offset: 0, bytes: 6 << 20 }));
        assert_eq!(tight.core, None);
        assert_eq!(tight.used_bytes, 6 << 20);
    }
}
