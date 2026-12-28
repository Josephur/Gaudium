//! Proved Gaudi 2 HBM, DMA window, alignment, and step-position bounds.
//!
//! Uses `gaudium_rattle::bounds` when `--features rattle` is enabled (and falls back cleanly
//! to the identical Rust implementation after `before_a_card()` closes Rattle or in default builds).

#[cfg(feature = "rattle")]
use gaudium_both::both::{self, Part, SameBits};

/// As `both::run`, but behind the close Rust answers at once: a card's worker asks for its spans in every step, and
/// `both::run` would take a lock there to count the call.
// TODO(rusty-bends-overhaul): behind the close no bounds check takes a lock, and each gets Rust's answer.
#[cfg(feature = "rattle")]
#[track_caller]
fn ask<T: SameBits>(bytes: usize, rust: impl Fn() -> T, rattle: impl Fn() -> T) -> T {
    if both::closed() {
        return rust();
    }
    both::run(Part::Bounds, bytes, rust, rattle)
}

/// Gaudi 2 HBM aperture base (Tier B: `g2cf_exec::arena`).
pub const HBM_BASE: u64 = 0x1001_6000_0000_0000;
/// Protected first 128 MiB of Gaudi 2 HBM (never read/written by host or NIC).
pub const HBM_GUARD_BYTES: u64 = 128 << 20;
/// Lowest safe HBM byte address.
pub const HBM_SAFE_LOW: u64 = HBM_BASE + HBM_GUARD_BYTES;
/// Exclusive upper bound of the 128 GiB HBM aperture.
pub const HBM_SAFE_HIGH: u64 = HBM_BASE + (128u64 << 30);

// TODO(rusty-bends-overhaul): no accepted span is empty, overflows u64, or touches [HBM_BASE, HBM_SAFE_LOW) or >= HBM_SAFE_HIGH.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn checked_hbm(addr: u64, offset: u64, bytes: u64) -> bool {
    #[cfg(feature = "rattle")]
    return ask(
        24,
        || checked_hbm_in_rust(addr, offset, bytes),
        || gaudium_rattle::bounds::checked_hbm(addr, offset, bytes),
    );
    #[cfg(not(feature = "rattle"))]
    checked_hbm_in_rust(addr, offset, bytes)
}

#[doc(hidden)]
pub fn checked_hbm_in_rust(addr: u64, offset: u64, bytes: u64) -> bool {
    if bytes == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(bytes) else {
        return false;
    };
    if offset.checked_add(bytes).is_none() {
        return false;
    }
    addr >= HBM_SAFE_LOW && end <= HBM_SAFE_HIGH
}

// TODO(rusty-bends-overhaul): accepted tile_tx_bytes fits [offset, offset+capacity) ⊆ [0, arena] and [HBM_SAFE_LOW, HBM_SAFE_HIGH].
#[cfg_attr(feature = "rattle", track_caller)]
pub fn tile_tx_bytes(
    base: u64,
    arena: u64,
    offset: u64,
    capacity: u64,
    row_bytes: u64,
    rows: u32,
) -> Option<u64> {
    #[cfg(feature = "rattle")]
    return ask(
        44,
        || tile_tx_bytes_in_rust(base, arena, offset, capacity, row_bytes, rows),
        || gaudium_rattle::bounds::tile_tx_bytes(base, arena, offset, capacity, row_bytes, rows),
    );
    #[cfg(not(feature = "rattle"))]
    tile_tx_bytes_in_rust(base, arena, offset, capacity, row_bytes, rows)
}

#[doc(hidden)]
pub fn tile_tx_bytes_in_rust(
    base: u64,
    arena: u64,
    offset: u64,
    capacity: u64,
    row_bytes: u64,
    rows: u32,
) -> Option<u64> {
    if offset > arena || capacity > arena - offset || base.checked_add(arena).is_none() {
        return None;
    }
    let count = if rows == 0 { 1u64 } else { u64::from(rows) };
    let bytes = row_bytes.checked_mul(count)?;
    if bytes > capacity {
        return None;
    }
    let addr = base.checked_add(offset)?;
    checked_hbm_in_rust(addr, offset, bytes).then_some(bytes)
}

// TODO(rusty-bends-overhaul): accepted window is non-empty, align-aligned, and ends at offset+bytes <= limit < 2^64.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn checked_aligned_window(offset: u64, bytes: u64, align: u64, limit: u64) -> Option<u64> {
    #[cfg(feature = "rattle")]
    return ask(
        32,
        || checked_aligned_window_in_rust(offset, bytes, align, limit),
        || gaudium_rattle::bounds::checked_aligned_window(offset, bytes, align, limit),
    );
    #[cfg(not(feature = "rattle"))]
    checked_aligned_window_in_rust(offset, bytes, align, limit)
}

#[doc(hidden)]
pub fn checked_aligned_window_in_rust(offset: u64, bytes: u64, align: u64, limit: u64) -> Option<u64> {
    if bytes == 0 || align == 0 || offset % align != 0 || bytes % align != 0 {
        return None;
    }
    if offset > limit || bytes > limit - offset {
        return None;
    }
    Some(offset + bytes)
}

// TODO(rusty-bends-overhaul): accepted step satisfies 0 < rows and cur_pos + rows <= ctx_bucket <= max_ctx < 2^64.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn checked_step_bounds(cur_pos: u64, rows: u64, ctx_bucket: u64, max_ctx: u64) -> bool {
    #[cfg(feature = "rattle")]
    return ask(
        32,
        || checked_step_bounds_in_rust(cur_pos, rows, ctx_bucket, max_ctx),
        || gaudium_rattle::bounds::checked_step_bounds(cur_pos, rows, ctx_bucket, max_ctx),
    );
    #[cfg(not(feature = "rattle"))]
    checked_step_bounds_in_rust(cur_pos, rows, ctx_bucket, max_ctx)
}

#[doc(hidden)]
pub fn checked_step_bounds_in_rust(cur_pos: u64, rows: u64, ctx_bucket: u64, max_ctx: u64) -> bool {
    rows > 0 && ctx_bucket <= max_ctx && cur_pos <= ctx_bucket && rows <= ctx_bucket - cur_pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hbm_window_and_edge_cases() {
        let low = HBM_SAFE_LOW;
        let high = HBM_SAFE_HIGH;
        assert!(!checked_hbm(low, 0, 0));
        assert!(!checked_hbm(low - 1, 0, 128));
        assert!(!checked_hbm(HBM_BASE, 0, 128));
        assert!(checked_hbm(low, 0, 1));
        assert!(checked_hbm(low, 0, high - low));
        assert!(!checked_hbm(low, 0, high - low + 1));
        assert!(!checked_hbm(high, 0, 1));
        assert!(!checked_hbm(u64::MAX, 0, 1));
        assert!(!checked_hbm(low, u64::MAX, 1));
        assert!(!checked_hbm(low, u64::MAX - 15, 16));
        assert!(checked_hbm(low, u64::MAX - 16, 16));
    }

    #[test]
    fn tile_tx_and_alignment_and_step_edge_cases() {
        let arena = 1024u64 << 20;
        let off = 256u64 << 20;
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, off, 4096, 256, 0), Some(256));
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, off, 4096, 256, 16), Some(4096));
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, off, 4096, 256, 17), None);
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, 0, 4096, 256, 1), None); // inside guard 128 MiB
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, off, 4096, 0, 1), None);
        assert_eq!(tile_tx_bytes(HBM_BASE, arena, off, u64::MAX, u64::MAX, 2), None);
        assert_eq!(tile_tx_bytes(u64::MAX - 64, 128, 0, 64, 32, 1), None);
        assert_eq!(tile_tx_bytes(HBM_BASE, 128, 256, 64, 32, 1), None);

        assert_eq!(checked_aligned_window(0, 128, 128, 256), Some(128));
        assert_eq!(checked_aligned_window(128, 128, 128, 256), Some(256));
        assert_eq!(checked_aligned_window(128, 129, 128, 512), None);
        assert_eq!(checked_aligned_window(1, 128, 128, 512), None);
        assert_eq!(checked_aligned_window(0, 0, 128, 512), None);
        assert_eq!(checked_aligned_window(0, 128, 0, 512), None);
        assert_eq!(checked_aligned_window(u64::MAX - 127, 128, 128, u64::MAX), None);
        assert_eq!(checked_aligned_window(128, 128, 128, 255), None);

        assert!(checked_step_bounds(0, 1, 512, 8192));
        assert!(checked_step_bounds(508, 4, 512, 8192));
        assert!(!checked_step_bounds(509, 4, 512, 8192));
        assert!(!checked_step_bounds(0, 0, 512, 8192));
        assert!(!checked_step_bounds(0, 1, 8193, 8192));
        assert!(!checked_step_bounds(u64::MAX, 1, u64::MAX, u64::MAX));
    }

    #[test]
    fn ten_thousand_randomized_cases_match_rust() {
        // Seeded deterministic PRNG covering both boundary hits and random spans.
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for _ in 0..2500 {
            let addr = match next() % 6 {
                0 => HBM_SAFE_LOW.wrapping_sub(next() % 256),
                1 => HBM_SAFE_HIGH.wrapping_sub(next() % 256),
                2 => HBM_SAFE_LOW.wrapping_add(next() % (1u64 << 32)),
                3 => u64::MAX.wrapping_sub(next() % 256),
                _ => next(),
            };
            let off = if next() % 4 == 0 { u64::MAX.wrapping_sub(next() % 64) } else { next() % (1u64 << 34) };
            let bytes = if next() % 5 == 0 { 0 } else { next() % (1u64 << 28) };
            assert_eq!(checked_hbm(addr, off, bytes), checked_hbm_in_rust(addr, off, bytes));
        }
        for _ in 0..2500 {
            let base = if next() % 2 == 0 { HBM_BASE } else { next() };
            let arena = next() % (1u64 << 36);
            let off = next() % (1u64 << 36);
            let cap = next() % (1u64 << 30);
            let rb = if next() % 4 == 0 { next() } else { next() % 65536 };
            let rows = if next() % 5 == 0 { 0 } else { (next() % 2048) as u32 };
            assert_eq!(
                tile_tx_bytes(base, arena, off, cap, rb, rows),
                tile_tx_bytes_in_rust(base, arena, off, cap, rb, rows)
            );
        }
        for _ in 0..2500 {
            let align = [0u64, 1, 2, 16, 128, 4096, 256 << 20][(next() % 7) as usize];
            let mul = align.max(1);
            let off = if next() % 2 == 0 { (next() % 10_000).saturating_mul(mul) } else { next() };
            let bytes = if next() % 2 == 0 { (next() % 10_000).saturating_mul(mul) } else { next() };
            let limit = if next() % 3 == 0 { u64::MAX } else { off.saturating_add(next() % 100_000) };
            assert_eq!(
                checked_aligned_window(off, bytes, align, limit),
                checked_aligned_window_in_rust(off, bytes, align, limit)
            );
        }
        for _ in 0..2500 {
            let max_ctx = if next() % 5 == 0 { u64::MAX } else { next() % 2_000_000 };
            let bucket = if next() % 4 == 0 { max_ctx.saturating_add(next() % 16) } else { next() % 2_000_000 };
            let pos = if next() % 5 == 0 { u64::MAX.wrapping_sub(next() % 8) } else { next() % 2_000_000 };
            let rows = if next() % 6 == 0 { 0 } else { next() % 4096 };
            assert_eq!(
                checked_step_bounds(pos, rows, bucket, max_ctx),
                checked_step_bounds_in_rust(pos, rows, bucket, max_ctx)
            );
        }
    }
}
