use super::pack::{mxfp4_tiled_code_pos, mxfp4_tiled_scale_pos};
use super::{extract_mxfp4_nibble, NibbleOrder};

/// Result of load-time exact dead-channel scanning for one MXFP4 expert `(w1, w2)`.
///
/// A hidden channel `j in 0..d_exp` is marked **dead** iff every `w1[j, :]` nibble is in `{0, 8}`
/// (`±0.0`) OR every `w2[:, j]` nibble is in `{0, 8}` (`±0.0`), provided EVERY scale in both `w1`
/// and `w2` of that expert is `< 253` (so `±0.0 * finite == ±0.0`, never `0 * Inf/NaN`).
/// Dead channels contribute mathematically exact `0.0` to every output token and are pruned
/// losslessly without re-quantizing any live weight or scale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveExpertScan {
    /// Sorted ascending original channel indices `0..d_exp` that are live.
    pub live_j: Vec<u16>,
    /// Number of 256-row tiles needed for compacted `w1`: `ceil(live_j.len() / 256)`.
    pub tiles_live: u32,
    /// Number of 2-column pairs needed for compacted `w2`: `ceil(live_j.len() / 2)`.
    pub pairs_live: u32,
    /// Prefix live counts of length `d_exp / 32 + 1`: original `w2` scale block `b` maps to
    /// compacted columns `[blk_off[b] .. blk_off[b + 1])`.
    pub blk_off: Vec<i32>,
    /// 4-aligned compacted living-column count (`sum_b ceil(cnt[b]/4)*4`) for V2 Pass 4b.
    pub l_live4: u32,
    /// Number of exact FP32 `w2` overflow residual entries (`> 10` octaves below row max) for V2.
    pub w2_ovf_entries: u32,
    /// Whether all `w1` scales of this expert lie in `[2, 252]`.
    pub w1_scales_normal: bool,
    /// Whether all `w2` scales of this expert lie in `[2, 252]`.
    pub w2_scales_normal: bool,
}

/// Scans one expert's raw checkpoint MXFP4 `(w1_codes, w1_scales, w2_codes, w2_scales)`
/// (`w1: [d_exp, d_lat]`, `w2: [d_lat, d_exp]`) and identifies all mathematically exact live
/// hidden channels `live_j` and per-32-block prefix counts `blk_off`.
// TODO(rusty-bends-overhaul): blk_off.len() == d_exp / 32 + 1, blk_off[0] == 0,
// blk_off[d_exp/32] == live_j.len(), blk_off is monotonic with step <= 32, and any dropped channel
// j has all w1[j,:] or all w2[:,j] nibbles in {0, 8} while all scales of the expert are < 253.
pub fn scan_mxfp4_live_expert(
    w1_codes: &[u8],
    w1_scales: &[u8],
    w2_codes: &[u8],
    w2_scales: &[u8],
    d_exp: usize,
    d_lat: usize,
    order: NibbleOrder,
) -> Result<LiveExpertScan, String> {
    if d_exp == 0 || d_exp % 256 != 0 || d_lat == 0 || d_lat % 256 != 0 {
        return Err(format!(
            "scan_mxfp4_live_expert requires d_exp ({d_exp}) and d_lat ({d_lat}) positive multiples of 256"
        ));
    }
    if d_exp > u16::MAX as usize {
        return Err(format!("d_exp {d_exp} exceeds u16::MAX"));
    }
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rb2 = d_exp / 2;
    let rs2 = d_exp / 32;
    if w1_codes.len() != d_exp * rb1
        || w1_scales.len() != d_exp * rs1
        || w2_codes.len() != d_lat * rb2
        || w2_scales.len() != d_lat * rs2
    {
        return Err(format!(
            "scan_mxfp4_live_expert length mismatch: w1=({},{}) w2=({},{}) for d_exp={d_exp} d_lat={d_lat}",
            w1_codes.len(),
            w1_scales.len(),
            w2_codes.len(),
            w2_scales.len()
        ));
    }

    let mut w1_normal = true;
    let mut w1_all_finite = true;
    for &s in w1_scales {
        if !(2..=252).contains(&s) {
            w1_normal = false;
            if s >= 253 {
                w1_all_finite = false;
            }
        }
    }
    let mut w2_normal = true;
    let mut w2_all_finite = true;
    for &s in w2_scales {
        if !(2..=252).contains(&s) {
            w2_normal = false;
            if s >= 253 {
                w2_all_finite = false;
            }
        }
    }

    let mut live_j = Vec::with_capacity(d_exp);
    let mut blk_off = vec![0i32; rs2 + 1];

    if !w1_all_finite || !w2_all_finite {
        // Conservative fail-safe: if any scale could produce +/-Inf or NaN (scale >= 253),
        // keep every channel live so 0 * Inf/NaN semantics remain untouched.
        for j in 0..d_exp {
            live_j.push(j as u16);
        }
        for b in 0..=rs2 {
            blk_off[b] = (b * 32) as i32;
        }
    } else {
        // Track non-zero w2 columns across all d_lat rows (bitmask of nibbles outside {0, 8}:
        // a byte has non-zero low nibble iff (b & 0x07) != 0, non-zero high nibble iff (b & 0x70) != 0).
        let mut w2_nz = vec![false; d_exp];
        match order {
            NibbleOrder::Interleaved => {
                // Fast word-level OR across all d_lat rows of w2_codes!
                let mut or_bytes = vec![0u8; rb2];
                for r in 0..d_lat {
                    let row = &w2_codes[r * rb2..(r + 1) * rb2];
                    for cp in 0..rb2 {
                        or_bytes[cp] |= row[cp] & 0x77;
                    }
                }
                for cp in 0..rb2 {
                    let m = or_bytes[cp];
                    if (m & 0x07) != 0 {
                        w2_nz[2 * cp] = true;
                    }
                    if (m & 0x70) != 0 {
                        w2_nz[2 * cp + 1] = true;
                    }
                }
            }
            NibbleOrder::SplitHalf => {
                for r in 0..d_lat {
                    let row = &w2_codes[r * rb2..(r + 1) * rb2];
                    for j in 0..d_exp {
                        if !w2_nz[j] && (extract_mxfp4_nibble(row, j, order) & 7) != 0 {
                            w2_nz[j] = true;
                        }
                    }
                }
            }
        }

        for b in 0..rs2 {
            blk_off[b] = live_j.len() as i32;
            for in_b in 0..32 {
                let j = b * 32 + in_b;
                if !w2_nz[j] {
                    continue;
                }
                let w1_row = &w1_codes[j * rb1..(j + 1) * rb1];
                let w1_has_nz = w1_row.iter().any(|&byte| (byte & 0x77) != 0);
                if w1_has_nz {
                    live_j.push(j as u16);
                }
            }
        }
        blk_off[rs2] = live_j.len() as i32;
    }

    let n_live = live_j.len() as u32;
    let (l_live4, w2_ovf_entries) =
        compute_v2_l_live4_and_ovf_count(w2_codes, w2_scales, d_exp, d_lat, &live_j, order);
    Ok(LiveExpertScan {
        live_j,
        tiles_live: n_live.div_ceil(256),
        pairs_live: n_live.div_ceil(2),
        blk_off,
        l_live4,
        w2_ovf_entries,
        w1_scales_normal: w1_normal,
        w2_scales_normal: w2_normal,
    })
}

/// Hard VLM ceiling (`ACT_BUF[128]` = 32 KiB <= 80 KiB Large VLM) for `v2_relu2_split_gaudi2.o`.
pub const V2_MAX_RELU2_DIM: usize = 8192;

/// Extra zero pairs appended to `w2_codes_lo` and `w2_codes_hi` so the 3-stage continuous
/// cross-block pipeline in `v2_mxfp4_deq_fp8_w2` always prefetches strictly in-bounds.
pub const V2_W2_TAIL_PAIRS: u32 = 4;

/// Power-of-two `n_chunks` (`1 << shift`) for `v2_mxfp4_deq_fp8_w2` (`8` for Flash/Nano `d_exp >= 1024`,
/// `4` for synthetic `d_exp = 512`, `2` for `d_exp = 256`).
pub const fn v2_w2_chunks_shift(d_exp: u32) -> u32 {
    let n_words = d_exp / 128; // (d_exp / 32) / 4
    if n_words >= 8 && n_words % 8 == 0 {
        3
    } else if n_words >= 4 && n_words % 4 == 0 {
        2
    } else if n_words >= 2 && n_words % 2 == 0 {
        1
    } else {
        0
    }
}

/// Computes exact 4-aligned living-column count `l_live4` and exact FP32 `w2` overflow entry
/// count `w2_ovf_entries` matching [`pack_mxfp4_v2_fp8_expert`] so [`V2Fp8WeightsPlan`] sizes
/// `w2_ovf_meta` / `w2_ovf_w` to the exact byte before uploading.
pub(super) fn compute_v2_l_live4_and_ovf_count(
    w2_c: &[u8],
    w2_s: &[u8],
    d_exp: usize,
    d_lat: usize,
    live_j: &[u16],
    order: NibbleOrder,
) -> (u32, u32) {
    let rb2 = d_exp / 2;
    let rs2 = d_exp / 32;
    let mut blk_cols: Vec<Vec<usize>> = vec![Vec::new(); rs2];
    for &j in live_j {
        blk_cols[(j as usize) / 32].push(j as usize);
    }
    let mut blk_c0 = vec![0usize; rs2];
    let mut l_live4 = 0usize;
    for b in 0..rs2 {
        blk_c0[b] = l_live4;
        let rc = blk_cols[b].len();
        if rc > 0 {
            l_live4 += rc.div_ceil(4) * 4;
        }
    }
    let mut ovf_entries = 0u32;
    let mut row_nz = vec![false; rs2];
    for n in 0..d_lat {
        let srow = &w2_s[n * rs2..(n + 1) * rs2];
        let wrow = &w2_c[n * rb2..(n + 1) * rb2];
        let mut max_s = 0u8;
        let mut min_s = 255u8;
        for b in 0..rs2 {
            let cols = &blk_cols[b];
            if cols.is_empty() {
                row_nz[b] = false;
                continue;
            }
            let mut has_nz = false;
            for &oj in cols {
                if (extract_mxfp4_nibble(wrow, oj, order) & 7) != 0 {
                    has_nz = true;
                    break;
                }
            }
            row_nz[b] = has_nz;
            if has_nz {
                let sc = srow[b];
                max_s = max_s.max(sc);
                min_s = min_s.min(sc);
            }
        }
        if max_s == 0 || max_s.saturating_sub(min_s) <= 10 {
            continue;
        }
        let e_base = max_s.saturating_sub(5);
        for b in 0..rs2 {
            if !row_nz[b] {
                continue;
            }
            let d = i32::from(srow[b]) - i32::from(e_base);
            if (-5..=5).contains(&d) {
                continue;
            }
            let c0 = blk_c0[b];
            let mut cur_key: Option<(usize, usize)> = None;
            for (off, &oj) in blk_cols[b].iter().enumerate() {
                if (extract_mxfp4_nibble(wrow, oj, order) & 7) == 0 {
                    continue;
                }
                let cl = c0 + off;
                let key = (cl >> 8, (cl >> 6) & 3);
                if cur_key != Some(key) {
                    ovf_entries += 1;
                    cur_key = Some(key);
                }
            }
        }
    }
    (l_live4 as u32, ovf_entries)
}

/// Packs one expert's compacted live `w1` rows (`live_j`) into tiled HBM buffers:
/// `dst_codes: [256, d_lat / 2, tiles_live]` and `dst_scales: [256, d_lat / 32, tiles_live]`.
/// Tail rows `[live_j.len() .. tiles_live * 256)` are zero-padded (`code = 0`, `scale = 127`).
// TODO(rusty-bends-overhaul): every live row lc < live_j.len() packs bit-identically to
// mxfp4_tiled_code_pos/scale_pos and every padding row decodes to +0.0 BF16.
pub fn pack_mxfp4_live_w1_into(
    src_codes: &[u8],
    src_scales: &[u8],
    d_exp: usize,
    d_lat: usize,
    live_j: &[u16],
    order: NibbleOrder,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<(), String> {
    let rb = d_lat / 2;
    let rs = d_lat / 32;
    let tiles_live = live_j.len().div_ceil(256);
    if src_codes.len() != d_exp * rb || src_scales.len() != d_exp * rs {
        return Err("pack_mxfp4_live_w1_into: source size mismatch".into());
    }
    if dst_codes.len() != 256 * rb * tiles_live || dst_scales.len() != 256 * rs * tiles_live {
        return Err("pack_mxfp4_live_w1_into: destination size mismatch".into());
    }
    dst_codes.fill(0);
    // Scale 127 = 2^0 = 1.0 (normal in [2, 252]) so padding rows decode cleanly as +0.0 even under fast_normal.
    dst_scales.fill(127);

    for (lc, &j_u16) in live_j.iter().enumerate() {
        let j = j_u16 as usize;
        if j >= d_exp {
            return Err(format!("live_j[{lc}] = {j} >= d_exp {d_exp}"));
        }
        let tt = lc / 256;
        let r = lc % 256;
        let w_row = &src_codes[j * rb..(j + 1) * rb];
        let s_row = &src_scales[j * rs..(j + 1) * rs];
        let byte_in_half = r >> 1;
        let shift = 4 * ((r & 1) as u32);
        match order {
            NibbleOrder::Interleaved => {
                for cp in 0..rb {
                    let byte = w_row[cp];
                    let base = (tt * rb + cp) * 256 + byte_in_half;
                    dst_codes[base] |= (byte & 0x0F) << shift;
                    dst_codes[base + 128] |= (byte >> 4) << shift;
                }
            }
            NibbleOrder::SplitHalf => {
                for col in 0..d_lat {
                    let nib = extract_mxfp4_nibble(w_row, col, order);
                    let (off, sh) = mxfp4_tiled_code_pos(d_lat, tt, col, r);
                    dst_codes[off] |= nib << sh;
                }
            }
        }
        for b in 0..rs {
            dst_scales[mxfp4_tiled_scale_pos(rs, tt, b, r)] = s_row[b];
        }
    }
    Ok(())
}

/// Packs one expert's compacted live `w2` columns (`live_j`) for one 256-row output tile `tt`
/// (`rows tt*256..(tt+1)*256`) into `[256, pairs_live]` (`U8`), using the exact 128-byte-half
/// `SW_UNPCK_4_TO_8` nibble layout read by `mxfp4_deq_w2_live_gaudi2.o`.
/// Also packs the expert's original unmodified `w2` scales `[256, d_exp / 32]` for tile `tt`.
// TODO(rusty-bends-overhaul): every live column lc < live_j.len() packs into pair lc>>1 half
// (lc&1)*128 with lo=row 2r, hi=row 2r+1; trailing odd half (when live_j.len() is odd) is zero.
pub fn pack_mxfp4_live_w2_tile_into(
    src_codes: &[u8],
    src_scales: &[u8],
    d_lat: usize,
    d_exp: usize,
    tt: usize,
    live_j: &[u16],
    order: NibbleOrder,
    dst_codes_tile: &mut [u8],
    dst_scales_tile: &mut [u8],
) -> Result<(), String> {
    let rb = d_exp / 2;
    let rs = d_exp / 32;
    let pairs_live = live_j.len().div_ceil(2);
    if src_codes.len() != d_lat * rb || src_scales.len() != d_lat * rs {
        return Err("pack_mxfp4_live_w2_tile_into: source size mismatch".into());
    }
    if (tt + 1) * 256 > d_lat {
        return Err(format!("tile {tt} out of range for d_lat={d_lat}"));
    }
    if dst_codes_tile.len() != 256 * pairs_live || dst_scales_tile.len() != 256 * rs {
        return Err("pack_mxfp4_live_w2_tile_into: destination size mismatch".into());
    }
    dst_codes_tile.fill(0);
    let row0 = tt * 256;
    for r in 0..256 {
        let src_row = row0 + r;
        let w_row = &src_codes[src_row * rb..(src_row + 1) * rb];
        let s_row = &src_scales[src_row * rs..(src_row + 1) * rs];
        let byte_in_half = r >> 1;
        let shift = 4 * ((r & 1) as u32);
        for (lc, &j_u16) in live_j.iter().enumerate() {
            let j = j_u16 as usize;
            let nib = extract_mxfp4_nibble(w_row, j, order);
            let p = lc >> 1;
            let half = 128 * (lc & 1);
            dst_codes_tile[p * 256 + half + byte_in_half] |= nib << shift;
        }
        for b in 0..rs {
            dst_scales_tile[b * 256 + r] = s_row[b];
        }
    }
    Ok(())
}

/// Computes the per-layer compacted hidden ceiling `d_exp_live` from the maximum per-expert live
/// channel count `max_n_live`: rounds up to a positive multiple of 256 (and to an even number of
/// 256-row tiles when `> 4,096` so `p_w1 = 2` divides evenly), capped at `d_exp_orig`.
// TODO(rusty-bends-overhaul): d_exp_live >= max_n_live, d_exp_live % 256 == 0,
// d_exp_live <= d_exp_orig, and if d_exp_live > 4096 then (d_exp_live / 256) % 2 == 0.
pub const fn round_d_exp_live(max_n_live: u32, d_exp_orig: u32) -> u32 {
    let mut tiles = if max_n_live == 0 { 1 } else { max_n_live.div_ceil(256) };
    if tiles > 16 && (tiles & 1) != 0 {
        tiles += 1;
    }
    let orig_tiles = d_exp_orig / 256;
    if tiles > orig_tiles {
        tiles = orig_tiles;
    }
    tiles * 256
}
