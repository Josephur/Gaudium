//! How the work of a kernel is split over the cores: the tiles of MXFP4 codes and the index spaces.
use super::*;

/// Splits a compacted live `w1` code pool `U8 [256, d_lat/2, total_w1_tiles]` into two contiguous
/// halves `(codes_lo, tiles_lo, codes_hi, tiles_hi)` each `<= i32::MAX` bytes and 128B aligned.
// TODO(rusty-bends-overhaul): tiles_lo + tiles_hi == total_w1_tiles when total_w1_tiles >= 2,
// both halves are 128-byte aligned and <= i32::MAX bytes.
pub(crate) fn split_mxfp4_live_w1_codes(
    codes: Span,
    d_lat: u32,
    total_w1_tiles: u32,
) -> Result<(Span, u32, Span, u32), String> {
    let tile_bytes = 256u64 * u64::from(d_lat / 2);
    let expect = u64::from(total_w1_tiles)
        .checked_mul(tile_bytes)
        .ok_or("live w1 codes byte overflow")?;
    if total_w1_tiles == 0 || codes.bytes() != expect {
        return Err(format!(
            "live w1 code span {} B != expected {expect} B (tiles={total_w1_tiles})",
            codes.bytes()
        ));
    }
    if total_w1_tiles == 1 {
        if tile_bytes > i32::MAX as u64 {
            return Err("single live w1 tile exceeds 2 GiB".into());
        }
        return Ok((codes, 1, codes, 1));
    }
    let t_lo = total_w1_tiles / 2;
    let t_hi = total_w1_tiles - t_lo;
    let lo_bytes = u64::from(t_lo) * tile_bytes;
    let hi_bytes = u64::from(t_hi) * tile_bytes;
    if lo_bytes > i32::MAX as u64 || hi_bytes > i32::MAX as u64 {
        return Err(format!(
            "live w1 split code halves ({lo_bytes} / {hi_bytes} B) exceed 2 GiB TPC U8 limit"
        ));
    }
    let lo = codes.subspan(0, lo_bytes).map_err(|e| format!("w1_live lo: {e}"))?;
    let hi = codes.subspan(lo_bytes, hi_bytes).map_err(|e| format!("w1_live hi: {e}"))?;
    Ok((lo, t_lo, hi, t_hi))
}

/// Splits a compacted live `w2` code pool `U8 [256, total_w2_pairs, nt2]` along `nt2` into two
/// contiguous halves `(codes_lo, nt_lo, codes_hi, nt_hi)` each `<= i32::MAX` bytes and 128B aligned.
// TODO(rusty-bends-overhaul): nt_lo + nt_hi == nt2 when nt2 >= 2, both halves are 128-byte aligned
// and <= i32::MAX bytes.
pub(crate) fn split_mxfp4_live_w2_codes(
    codes: Span,
    nt2: u32,
    total_w2_pairs: u32,
) -> Result<(Span, u32, Span, u32), String> {
    let tile_bytes = 256u64
        .checked_mul(u64::from(total_w2_pairs))
        .ok_or("live w2 tile byte overflow")?;
    let expect = u64::from(nt2)
        .checked_mul(tile_bytes)
        .ok_or("live w2 codes byte overflow")?;
    if nt2 == 0 || total_w2_pairs == 0 || codes.bytes() != expect {
        return Err(format!(
            "live w2 code span {} B != expected {expect} B (nt2={nt2}, pairs={total_w2_pairs})",
            codes.bytes()
        ));
    }
    if nt2 == 1 {
        if tile_bytes > i32::MAX as u64 {
            return Err("single live w2 tile exceeds 2 GiB".into());
        }
        return Ok((codes, 1, codes, 1));
    }
    let nt_lo = nt2 / 2;
    let nt_hi = nt2 - nt_lo;
    let lo_bytes = u64::from(nt_lo) * tile_bytes;
    let hi_bytes = u64::from(nt_hi) * tile_bytes;
    if lo_bytes > i32::MAX as u64 || hi_bytes > i32::MAX as u64 {
        return Err(format!(
            "live w2 split code halves ({lo_bytes} / {hi_bytes} B) exceed 2 GiB TPC U8 limit"
        ));
    }
    let lo = codes.subspan(0, lo_bytes).map_err(|e| format!("w2_live lo: {e}"))?;
    let hi = codes.subspan(lo_bytes, hi_bytes).map_err(|e| format!("w2_live hi: {e}"))?;
    Ok((lo, nt_lo, hi, nt_hi))
}

/// Splits a packed MXFP4 code pool `codes` into two contiguous halves `(codes_lo, e_lo, codes_hi, e_hi)`
/// so each `Element::U8` TPC tensor stays strictly below Gaudi 2's 2 GiB (`i32::MAX`) coordinate
/// limit (e.g. Flash 422B `2.625 GiB` -> two `1.3125 GiB` views, zero HBM layout change).
/// For `experts == 1`, binds `codes_hi = codes_lo` with `e_lo = 1` (unreachable in kernel).
// TODO(rusty-bends-overhaul): codes_lo covers experts 0..e_lo and codes_hi covers e_lo..E,
// both 128-byte aligned and <= i32::MAX bytes; e_lo + e_hi == E when E >= 2.
pub(crate) fn split_mxfp4_codes(
    codes: Span,
    ext: W4TiledExtents,
) -> Result<(Span, u32, Span, u32), String> {
    if codes.bytes() != ext.code_bytes {
        return Err(format!(
            "MXFP4 code span {} B != planned {} B",
            codes.bytes(),
            ext.code_bytes
        ));
    }
    let e_total = u32::try_from(ext.experts).map_err(|_| "expert count exceeds u32")?;
    if e_total == 0 {
        return Err("MXFP4 code pool has 0 experts".into());
    }
    let per_e = ext.expert_code_bytes();
    if e_total == 1 {
        if per_e > i32::MAX as u64 {
            return Err(format!("single MXFP4 expert {per_e} B exceeds 2 GiB U8 tensor limit"));
        }
        return Ok((codes, 1, codes, 1));
    }
    let e_lo = e_total / 2;
    let e_hi = e_total - e_lo;
    let lo_bytes = u64::from(e_lo)
        .checked_mul(per_e)
        .ok_or("MXFP4 codes_lo byte overflow")?;
    let hi_bytes = u64::from(e_hi)
        .checked_mul(per_e)
        .ok_or("MXFP4 codes_hi byte overflow")?;
    if lo_bytes > i32::MAX as u64 || hi_bytes > i32::MAX as u64 {
        return Err(format!(
            "MXFP4 split code halves ({lo_bytes} B / {hi_bytes} B) exceed Gaudi 2 2 GiB U8 tensor limit"
        ));
    }
    let lo = codes
        .subspan(0, lo_bytes)
        .map_err(|e| format!("codes_lo subspan: {e}"))?;
    let hi = codes
        .subspan(lo_bytes, hi_bytes)
        .map_err(|e| format!("codes_hi subspan: {e}"))?;
    Ok((lo, e_lo, hi, e_hi))
}

/// Splits a 5D index-space grid into 1..=24 non-empty boxes for Gaudi 2's 24 TPC cores,
/// dividing the largest dimensions first.
// TODO(rusty-bends-overhaul): returned IndexSpace covers `grid` exactly with 1..=24 boxes.
pub(crate) fn split_grid(grid: [u32; 5]) -> Result<IndexSpace, String> {
    if grid.contains(&0) {
        return Err(format!("empty TPC index space {grid:?}"));
    }
    let mut order: Vec<usize> = (0..5).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(grid[i]));
    let mut boxes = grid;
    let mut left = 24u32;
    for i in order {
        if left <= 1 {
            break;
        }
        let parts = grid[i].min(left);
        boxes[i] = grid[i].div_ceil(parts);
        left /= grid[i].div_ceil(boxes[i]);
    }
    let space = IndexSpace { base: [0; 5], grid, box_size: boxes, first_tpc: 0 };
    worker_count(space).map_err(|e| e.to_string())?;
    Ok(space)
}

/// Optimal 24-core balanced partition of a 3D grid `[n0, n1, n2, 1, 1]`, minimizing worst-case
/// per-core work `ceil(n0/p0) * ceil(n1/p1) * ceil(n2/p2)` subject to `actual_boxes <= 24`.
// TODO(rusty-bends-overhaul): returned IndexSpace covers `[n0, n1, n2]` exactly with 1..=24 boxes.
pub(crate) fn space_3d_balanced(n0: u32, n1: u32, n2: u32) -> Result<IndexSpace, String> {
    if n0 == 0 || n1 == 0 || n2 == 0 {
        return Err(format!("empty 3D TPC index space [{n0}, {n1}, {n2}]"));
    }
    let mut best_work = u64::MAX;
    let mut best_boxes = [n0, n1, n2, 1, 1];
    let mut best_cores = 0u32;
    for p0 in 1..=24u32.min(n0) {
        let b0 = n0.div_ceil(p0);
        let c0 = n0.div_ceil(b0);
        for p1 in 1..=(24 / c0).min(n1) {
            let b1 = n1.div_ceil(p1);
            let c1 = n1.div_ceil(b1);
            let rem = 24 / (c0 * c1);
            if rem == 0 {
                continue;
            }
            let p2 = rem.min(n2);
            let b2 = n2.div_ceil(p2);
            let c2 = n2.div_ceil(b2);
            let cores = c0 * c1 * c2;
            if cores == 0 || cores > 24 {
                continue;
            }
            let work = u64::from(b0) * u64::from(b1) * u64::from(b2);
            if work < best_work || (work == best_work && cores > best_cores) {
                best_work = work;
                best_cores = cores;
                best_boxes = [b0, b1, b2, 1, 1];
            }
        }
    }
    let space = IndexSpace {
        base: [0; 5],
        grid: [n0, n1, n2, 1, 1],
        box_size: best_boxes,
        first_tpc: 0,
    };
    worker_count(space).map_err(|e| e.to_string())?;
    Ok(space)
}

pub(crate) fn space_1d(n0: u32) -> Result<IndexSpace, String> {
    split_grid([n0, 1, 1, 1, 1])
}

pub(crate) fn space_2d(n0: u32, n1: u32) -> Result<IndexSpace, String> {
    split_grid([n0, n1, 1, 1, 1])
}

/// 24-core strided-lane 2D grid `[g_stride, ceil(m / g_stride), 1, 1, 1]` with `box_size =
/// [1, ceil(m / g_stride), 1, 1, 1]`, giving each TPC core one interleaved lane `c, c+24, ...`
/// so sparse/empty slots distribute evenly across all 24 cores.
// TODO(rusty-bends-overhaul): returned IndexSpace covers `[g_stride, ceil(m/g_stride)]` with `g_stride <= 24` boxes.
pub(crate) fn space_interleaved_24(m: u32) -> Result<(u32, IndexSpace), String> {
    if m == 0 {
        return Err("empty interleaved TPC index space".into());
    }
    let g_stride = 24u32.min(m);
    let n_blk = m.div_ceil(g_stride);
    let space = IndexSpace {
        base: [0; 5],
        grid: [g_stride, n_blk, 1, 1, 1],
        box_size: [1, n_blk, 1, 1, 1],
        first_tpc: 0,
    };
    worker_count(space).map_err(|e| e.to_string())?;
    Ok((g_stride, space))
}
