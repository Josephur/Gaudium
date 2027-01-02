//! Converts 4-bit experts to the compacted FP8 form of the second expert path.

use crate::decisions::{
    v2_w2_activation, v2_w2_group_read, v2_w2_pair_read, v2_w2_pair_tag, V2_W2_GROUP_OUTPUTS, V2_W2_PAIR_MIN_ROWS,
};
use super::live::{v2_w2_chunks_shift, V2_MAX_RELU2_DIM};
use super::{extract_mxfp4_nibble, mxfp4_value_f32, NibbleOrder};
use super::live::{build_interleaved_blk_masks, interleaved_blk_has_nz, v2_row_base_exp, INTERLEAVED_FULL_NZ_MASK};

/// One 64-element exact FP32 overflow residual entry for `v2_comb_2row_gaudi2.o` (carries
/// >10-octave `w2` blocks losslessly so 0 original weights are altered across all layers).
#[derive(Debug, Clone)]
pub struct V2W2OvfEntry {
    pub local_n: i32,
    pub ti: i32,
    pub q: i32,
    pub w64: [f32; 64],
}

/// The one activation of a row of `tiles` tiles an entry reads, if its dot is exactly that product:
/// one normal weight, and `+0.0` in the other 63 lanes.
fn single_activation(entry: &V2W2OvfEntry, tiles: u32) -> Option<u32> {
    let mut lanes = entry.w64.iter().enumerate().filter(|(_, w)| w.to_bits() != 0);
    let (lane, weight) = lanes.next()?;
    if lanes.next().is_some() || !weight.is_normal() {
        return None;
    }
    v2_w2_activation(u32::try_from(entry.ti).ok()?, u32::try_from(entry.q).ok()?, lane as u32, tiles)
}

/// Appends the overflow entries of one expert and one group of 128 outputs in the form
/// `v2_comb_2row_gaudi2.c` reads, always `entries.len()` of the `records` of the table, and returns how
/// many outputs a grouped pair covers (0 without one). `tiles` is the width of an activation row.
///
/// Where at least [`V2_W2_PAIR_MIN_ROWS`] outputs read nothing but the same activation in their first
/// entry, these entries become one pair of records in front, `{!lane, ti, q, n}` and `{!lane, ti, q, 0}`,
/// whose weights are those of outputs 0..64 and 64..128 (0 for an output without one). The `n - 2`
/// entries behind the pair keep their order, and records nobody reads are zero. The sums of an output
/// keep their order since only its first entry moves, and two outputs never share a sum. Whatever the
/// decisions refuse stays as single entries, and [`check_w2_corrections`] judges those.
// TODO(proof #1217): the sequence of (output, window, weights) per output equals that of `entries`.
// (the bounds of the pair, its length and its tag are proved in safety/v2_moe_sram.rt)
pub(crate) fn append_w2_corrections(
    entries: &[V2W2OvfEntry], tiles: u32, records: u32, meta: &mut Vec<i32>, weights: &mut Vec<f32>,
) -> usize {
    let mut seen = [false; V2_W2_GROUP_OUTPUTS as usize];
    let mut coords: Vec<(u32, u32)> = Vec::new();
    let mut first = vec![None; entries.len()];
    if entries.len() >= V2_W2_PAIR_MIN_ROWS as usize {
        for (entry, slot) in entries.iter().zip(&mut first) {
            let Some(met) = usize::try_from(entry.local_n).ok().and_then(|n| seen.get_mut(n)) else { continue };
            if std::mem::replace(met, true) {
                continue;
            }
            *slot = single_activation(entry, tiles);
            if let Some(at) = *slot {
                match coords.iter_mut().find(|c| c.0 == at) {
                    Some(c) => c.1 += 1,
                    None => coords.push((at, 1)),
                }
            }
        }
    }
    let pair = coords.into_iter().max_by_key(|&(at, rows)| (rows, std::cmp::Reverse(at))).and_then(|(at, rows)| {
        let (start, count) = (u32::try_from(meta.len() / 4).ok()?, u32::try_from(entries.len()).ok()?);
        let read = v2_w2_pair_read(start, count, records, rows)?;
        Some((at, rows, v2_w2_pair_tag(at % 64)? as i32, read as i32))
    });
    let single = |e: &V2W2OvfEntry, meta: &mut Vec<i32>, weights: &mut Vec<f32>| {
        meta.extend_from_slice(&[e.local_n, e.ti, e.q, 0]);
        weights.extend_from_slice(&e.w64);
    };
    let Some((at, rows, tag, read)) = pair else {
        entries.iter().for_each(|e| single(e, meta, weights));
        return 0;
    };
    let mut both = [0.0f32; V2_W2_GROUP_OUTPUTS as usize];
    for (e, _) in entries.iter().zip(&first).filter(|(_, f)| **f == Some(at)) {
        both[e.local_n as usize] = e.w64[(at % 64) as usize];
    }
    let (ti, q) = ((at / 256) as i32, (at / 64 % 4) as i32);
    meta.extend_from_slice(&[tag, ti, q, read, tag, ti, q, 0]);
    weights.extend_from_slice(&both);
    entries.iter().zip(&first).filter(|(_, f)| **f != Some(at)).for_each(|(e, _)| single(e, meta, weights));
    let padding = rows as usize - 2;
    meta.resize(meta.len() + 4 * padding, 0);
    weights.resize(weights.len() + 64 * padding, 0.0);
    rows as usize
}

/// Refuses finished overflow tables of a block if `v2_comb_2row_gaudi2.c` would read a record outside them,
/// an activation outside a row of `tiles` tiles, or write an output outside its group of 128.
/// The loader appends groups in index order. Check their full reserved ranges, including
/// unread padding, and recompute a pair's read length from its actual output mask.
pub(crate) fn check_w2_corrections(idx: &[i32], meta: &[i32], weights: &[f32], tiles: u32) -> Result<(), String> {
    let records = u32::try_from(meta.len() / 4).map_err(|_| "too many W2 corrections")?;
    if meta.len() % 4 != 0 || meta.len().checked_mul(16) != Some(weights.len()) || idx.len() % 2 != 0 {
        return Err("W2 correction tables of different lengths".into());
    }
    let mut next = 0;
    for (group, at) in idx.chunks_exact(2).enumerate().filter(|(_, at)| at[1] != 0) {
        let bad = |why: &str| format!("W2 corrections of group {group} (start {}, count {}): {why}", at[0], at[1]);
        let [Ok(start), Ok(count)] = [at[0], at[1]].map(u32::try_from) else { return Err(bad("negative range")) };
        let words = |p: u32| meta.get(4 * p as usize..).and_then(|m| m.get(..4));
        let head = words(start).ok_or_else(|| bad("outside the table"))?;
        let read = v2_w2_group_read(start, count, records, head[0] as u32, head[3] as u32)
            .ok_or_else(|| bad("a range or a pair the kernel cannot read"))?;
        if start < next {
            return Err(bad("overlap with an earlier group"));
        }
        next = start + count; // bounded by records in v2_w2_group_read
        if head[0] < 0 {
            if words(start + 1) != Some(&[head[0], head[1], head[2], 0][..]) {
                return Err(bad("inconsistent pair header"));
            }
            let pair = &weights[64 * start as usize..64 * (start as usize + 2)];
            let mut outputs = 0;
            for &w in pair {
                if w.to_bits() == 0 {
                    continue;
                }
                if !w.is_normal() {
                    return Err(bad("a paired weight is neither normal nor positive zero"));
                }
                outputs += 1;
            }
            if v2_w2_pair_read(start, count, records, outputs) != Some(read) {
                return Err(bad("pair length disagrees with its weights"));
            }
        }
        for p in start..start + read {
            let w = words(p).ok_or_else(|| bad("outside the table"))?;
            // (the second record of a pair gives only its weights)
            let lane = if head[0] < 0 && p < start + 2 { !head[0] } else { 0 };
            let output = if head[0] < 0 && p < start + 2 { 0 } else { w[0] };
            let [Ok(ti), Ok(q), Ok(lane)] = [w[1], w[2], lane].map(u32::try_from) else { return Err(bad("a negative position")) };
            if v2_w2_activation(ti, q, lane, tiles).is_none() || !(0..V2_W2_GROUP_OUTPUTS as i32).contains(&output) {
                return Err(bad(&format!("record {p} {w:?} is outside {tiles} tiles or the group")));
            }
        }
    }
    Ok(())
}

/// V2 Pass 4b FP8-143 4-aligned living-row compacted weights for one MXFP4 expert:
/// - drops dead channels (`live_j`) with zero re-quantization,
/// - pads each non-empty `w2` 32-block to a multiple of 4 (`l_live4`) for the SLM-cached continuous
///   cross-block 3-stage pipeline in `v2_mxfp4_deq_fp8_w2`,
/// - factors per-row power-of-two scales `R1/R2[n] = bf16(2^(e_base[n] - 127))` using ONLY blocks
///   with non-zero nibbles (`has_nz`), storing `dist_shift = ((5 - d) << 3)` in `[0..=80]` (`0xFF`
///   for zeros/overflows) for 3-VPU-op `v_u8_sub_b(..., SW_SAT)` unpacking,
/// - carries 100% of `>10`-octave `w2` blocks at exact FP32 in `w2_ovf_by_c128` (0 weights changed!)
///   and refuses any `w1` span `> 10` octaves or `l_pad > 8192`.
#[derive(Debug, Clone)]
pub struct V2Fp8ExpertPacked {
    pub l_live4: u32,
    pub l_pad: u32,
    pub tiles_w1: u32,
    pub w2_pairs: u32,
    /// `U8 [256, d_lat / 2, tiles_w1]` (`SW_UNPCK_4_TO_8` interleaved rows `(2j, 2j+1)`).
    pub w1_codes_fp8: Vec<u8>,
    /// `U8 [256, d_lat / 32, tiles_w1]`: `dist_shift = ((5 - d) << 3)` (`0xFF` = zero).
    pub w1_dshifts: Vec<u8>,
    /// `BF16 [256, tiles_w1]`: per-row power-of-two `R1 = 2^(e_base - 127)`.
    pub w1_r1_scale: Vec<u16>,
    /// `U8 [256, w2_pairs, d_lat / 256]`: 4-aligned contiguous living columns per `d_lat` tile.
    pub w2_codes_live: Vec<u8>,
    /// `U8 [256, d_exp / 32, d_lat / 256]`: `dist_shift = ((5 - d) << 3)` (`0xFF` = zero/ovf).
    pub w2_dshifts: Vec<u8>,
    /// `BF16 [d_lat]`: per-row power-of-two `R2 = 2^(e_base - 127)`.
    pub w2_r2_scale: Vec<u16>,
    /// `I32 [d_exp / 128 + n_chunks]`: packed 4x `u8` `cnt4[b]` followed by `ch_c0[ch]`.
    pub w2_blk_meta: Vec<i32>,
    /// Per-`c128` exact FP32 overflow entries for `w2` blocks with `d < -5` (0 weights lost!).
    pub w2_ovf_by_c128: Vec<Vec<V2W2OvfEntry>>,
    pub w2_ovf_blks: usize,
}

impl V2Fp8ExpertPacked {
    /// Materialize the exact BLayout::Kn bytes the two V2 unpack kernels would
    /// write. The separate R1, R2 and FP32 overflow tables are shared unchanged.
    // TODO(proof #1217): both outputs have l_pad*d_lat bytes, including zero padding and zero residual positions.
    pub(crate) fn expand_kn(&self) -> Result<(Vec<u8>, Vec<u8>), String> {
        let lat = self.w2_r2_scale.len();
        let pad = self.l_pad as usize;
        let size = pad.checked_mul(lat).ok_or("V2 FP8 size overflow")?;
        let mut w1 = vec![0; size];
        let mut w2 = vec![0; size];
        // E2M1 at the maximum block exponent. SW_SAT maps both signs of
        // zero and blocks with the overflow sentinel (255) to positive zero.
        const LUT: [u8; 16] = [
            0, 0x58, 0x60, 0x64, 0x68, 0x6c, 0x70, 0x74,
            0, 0xd8, 0xe0, 0xe4, 0xe8, 0xec, 0xf0, 0xf4,
        ];
        let unpack = |src: &[u8], shifts: &[u8], dst: &mut [u8]| {
            for (i, &pair) in src.iter().enumerate() {
                dst[2*i] = LUT[(pair & 15) as usize].saturating_sub(shifts[2*i]);
                dst[2*i+1] = LUT[(pair >> 4) as usize].saturating_sub(shifts[2*i+1]);
            }
        };
        for tile in 0..pad / 256 {
            for k in 0..lat {
                let src = (tile * lat + k) * 128;
                let shift = (tile * (lat / 32) + k / 32) * 256;
                let dst = k * pad + tile * 256;
                unpack(&self.w1_codes_fp8[src..src+128], &self.w1_dshifts[shift..], &mut w1[dst..]);
            }
        }
        let blocks = self.w2_dshifts.len() / lat;
        let mut col = 0;
        for b in 0..blocks {
            let count = self.w2_blk_meta[b / 4].to_le_bytes()[b % 4] as usize * 4;
            for tile in 0..lat / 256 {
                let shift = (tile * blocks + b) * 256;
                for k in col..col + count {
                    let src = (tile * self.w2_pairs as usize * 2 + k) * 128;
                    let dst = k * lat + tile * 256;
                    unpack(&self.w2_codes_live[src..src+128], &self.w2_dshifts[shift..], &mut w2[dst..]);
                }
            }
            col += count;
        }
        if col != self.l_live4 as usize {
            return Err("V2 FP8 column count differs from scan".into());
        }
        Ok((w1, w2))
    }
}

/// Packs one MXFP4 expert's living channels into V2 Pass 4b's 3-VPU-op FP8-143 format using
/// pre-scanned `live_j` (strictly ascending indices in `0..d_exp`). Refuses reserved NaN scale
/// 255, `l_pad > 8192`, or any `w1` non-zero block with scale span `> 10` octaves.
// TODO(proof #1217): every surviving (code, dist_shift) has dist_shift in 0..=80 so
// v_u8_sub_b(lut[code], dist_shift, SW_SAT) stays strictly inside normal FP8-143 exponents [1..14]
// and reconstructs exact `E2M1 * 2^(s - 127)` for all 16 codes; every >10-octave non-zero w2 block
// is preserved losslessly in `w2_ovf_by_c128` (0 original weights altered).
pub fn pack_mxfp4_v2_fp8_expert(
    w1_c: &[u8],
    w1_s: &[u8],
    w2_c: &[u8],
    w2_s: &[u8],
    d_exp: usize,
    d_lat: usize,
    live_j: &[u16],
    order: NibbleOrder,
) -> Result<V2Fp8ExpertPacked, String> {
    if d_exp == 0 || d_exp % 256 != 0 || d_lat == 0 || d_lat % 256 != 0 {
        return Err(format!(
            "pack_mxfp4_v2_fp8_expert requires d_exp ({d_exp}) and d_lat ({d_lat}) positive multiples of 256"
        ));
    }
    if d_exp > V2_MAX_RELU2_DIM {
        return Err(format!(
            "pack_mxfp4_v2_fp8_expert: d_exp={d_exp} exceeds VLM cap {V2_MAX_RELU2_DIM}"
        ));
    }
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rb2 = d_exp / 2;
    let rs2 = d_exp / 32;
    let tiles2 = d_lat / 256;
    let n_chunks = 1usize << v2_w2_chunks_shift(d_exp as u32);
    if !rs2.is_multiple_of(4 * n_chunks) {
        return Err(format!(
            "pack_mxfp4_v2_fp8_expert: nblk2={rs2} not divisible by 4*n_chunks ({})",
            4 * n_chunks
        ));
    }
    if w1_c.len() != d_exp * rb1
        || w1_s.len() != d_exp * rs1
        || w2_c.len() != d_lat * rb2
        || w2_s.len() != d_lat * rs2
    {
        return Err(format!(
            "pack_mxfp4_v2_fp8_expert slice mismatch for d_exp={d_exp} d_lat={d_lat}"
        ));
    }
    if w1_s.contains(&255) || w2_s.contains(&255) {
        return Err("pack_mxfp4_v2_fp8_expert: reserved UE8M0 NaN scale (255) unsupported".into());
    }

    let mut blk_cols: Vec<Vec<usize>> = vec![Vec::new(); rs2];
    for &j_u16 in live_j {
        let j = j_u16 as usize;
        if j >= d_exp {
            return Err(format!("pack_mxfp4_v2_fp8_expert: live_j entry {j} >= d_exp {d_exp}"));
        }
        blk_cols[j / 32].push(j);
    }

    let n_words = rs2 / 4;
    let b_per_ch = rs2 / n_chunks;
    let mut w2_blk_meta = vec![0i32; n_words + n_chunks];
    let mut blk_c0_live = vec![0usize; rs2];
    let mut aligned_cols: Vec<Option<usize>> = Vec::with_capacity(d_exp);
    for b in 0..rs2 {
        if b % b_per_ch == 0 {
            w2_blk_meta[n_words + (b / b_per_ch)] = aligned_cols.len() as i32;
        }
        blk_c0_live[b] = aligned_cols.len();
        let raw_cnt = blk_cols[b].len();
        if raw_cnt > 0 {
            let cnt4 = raw_cnt.div_ceil(4);
            let cnt_aligned = cnt4 * 4;
            let shift = (b & 3) * 8;
            w2_blk_meta[b >> 2] |= ((cnt4 as u32) << shift) as i32;
            for &orig_j in &blk_cols[b] {
                aligned_cols.push(Some(orig_j));
            }
            for _ in raw_cnt..cnt_aligned {
                aligned_cols.push(None);
            }
        }
    }
    let l_live4 = aligned_cols.len();
    debug_assert!(l_live4 <= d_exp && l_live4.is_multiple_of(4));
    let l_pad = l_live4.next_multiple_of(256).max(256);
    if l_pad > V2_MAX_RELU2_DIM {
        return Err(format!("l_pad={l_pad} exceeds VLM cap {V2_MAX_RELU2_DIM}"));
    }
    let tiles_w1 = l_pad / 256;
    let w2_pairs = (l_live4 / 2).max(2);

    // 1. Pack 4-aligned living w1 rows [256, rb1, tiles_w1], dist_shift [256, rs1, tiles_w1], R1 [256, tiles_w1].
    //    Write directly into tiled `w1_codes_fp8` (zero transient `l_pad * d_lat` allocation);
    //    blocks with `!blk_nz[b]` are skipped so all-zero blocks (including `-0.0` nibbles) stay 0.
    // TODO(proof #1217): direct w1 packing writes the exact bit layout of tiled pairs `(2*i, 2*i+1)`
    // with zero-block nibbles cleared to 0, identical to two-pass packing via `row_codes`.
    let mut w1_codes_fp8 = vec![0u8; 256 * rb1 * tiles_w1];
    let mut w1_dshifts = vec![0xFFu8; 256 * rs1 * tiles_w1];
    let mut w1_r1_scale = vec![0x3F80u16; 256 * tiles_w1];
    let mut blk_nz = vec![false; rs1];

    for (r_new, &col_opt) in aligned_cols.iter().enumerate() {
        let Some(r_orig) = col_opt else {
            continue;
        };
        let srow = &w1_s[r_orig * rs1..(r_orig + 1) * rs1];
        let wrow = &w1_c[r_orig * rb1..(r_orig + 1) * rb1];
        let mut max_s = 0u8;
        let mut row_has_nz = false;
        for b in 0..rs1 {
            let has_nz = match order {
                NibbleOrder::Interleaved => {
                    interleaved_blk_has_nz(&wrow[b * 16..(b + 1) * 16], INTERLEAVED_FULL_NZ_MASK)
                }
                NibbleOrder::SplitHalf => (0..32)
                    .any(|jj| (extract_mxfp4_nibble(wrow, 32 * b + jj, order) & 7) != 0),
            };
            blk_nz[b] = has_nz;
            if has_nz {
                row_has_nz = true;
                max_s = max_s.max(srow[b]);
            }
        }
        let e_base = v2_row_base_exp(row_has_nz, max_s);
        let ti = r_new / 256;
        let rl = r_new % 256;
        let pair_i = rl >> 1;
        let nib_shift = (rl & 1) << 2;
        w1_r1_scale[ti * 256 + rl] = u16::from(e_base) << 7;
        for b in 0..rs1 {
            if !blk_nz[b] {
                continue;
            }
            let sc = srow[b];
            let d = i32::from(sc) - i32::from(e_base);
            if !(-5..=5).contains(&d) {
                return Err(format!(
                    "w1 row {r_orig} blk {b} has scale span > 10 (sc={sc}, e_base={e_base}); refusing to alter original weights"
                ));
            }
            w1_dshifts[(ti * rs1 + b) * 256 + rl] = ((5 - d) << 3) as u8;
            let kp0 = b * 16;
            match order {
                NibbleOrder::Interleaved => {
                    for jj in 0..16 {
                        let kp = kp0 + jj;
                        let byte = wrow[kp];
                        let base = (ti * rb1 + kp) * 256;
                        w1_codes_fp8[base + pair_i] |= (byte & 0x0F) << nib_shift;
                        w1_codes_fp8[base + 128 + pair_i] |= (byte >> 4) << nib_shift;
                    }
                }
                NibbleOrder::SplitHalf => {
                    for jj in 0..16 {
                        let kp = kp0 + jj;
                        let n0 = extract_mxfp4_nibble(wrow, 2 * kp, order);
                        let n1 = extract_mxfp4_nibble(wrow, 2 * kp + 1, order);
                        let base = (ti * rb1 + kp) * 256;
                        w1_codes_fp8[base + pair_i] |= n0 << nib_shift;
                        w1_codes_fp8[base + 128 + pair_i] |= n1 << nib_shift;
                    }
                }
            }
        }
    }

    // 2. Pack 4-aligned living w2 columns + exact FP32 overflow entries (0 weights changed!).
    let mut w2_codes_live = vec![0u8; 256 * w2_pairs * tiles2];
    let mut w2_dshifts = vec![0xFFu8; 256 * rs2 * tiles2];
    let mut w2_r2_scale = vec![0u16; d_lat];
    let n_c128 = d_lat / 128;
    let mut w2_ovf_by_c128: Vec<Vec<V2W2OvfEntry>> = (0..n_c128).map(|_| Vec::new()).collect();
    let mut w2_ovf_blks = 0usize;
    let mut is_ovf = vec![false; d_lat * rs2];
    let mut row_blk_nz = vec![false; rs2];
    let blk_masks = if order == NibbleOrder::Interleaved {
        build_interleaved_blk_masks(&blk_cols)
    } else {
        Vec::new()
    };

    for n in 0..d_lat {
        let srow = &w2_s[n * rs2..(n + 1) * rs2];
        let wrow = &w2_c[n * rb2..(n + 1) * rb2];
        let mut max_s = 0u8;
        let mut row_has_nz = false;
        for b in 0..rs2 {
            let has_nz = if order == NibbleOrder::Interleaved {
                let m = blk_masks[b];
                if (m[0] | m[1]) == 0 {
                    false
                } else {
                    interleaved_blk_has_nz(&wrow[b * 16..(b + 1) * 16], m)
                }
            } else {
                let cols = &blk_cols[b];
                if cols.is_empty() {
                    false
                } else {
                    cols.iter()
                        .any(|&orig_j| (extract_mxfp4_nibble(wrow, orig_j, order) & 7) != 0)
                }
            };
            row_blk_nz[b] = has_nz;
            if has_nz {
                row_has_nz = true;
                max_s = max_s.max(srow[b]);
            }
        }
        let e_base = v2_row_base_exp(row_has_nz, max_s);
        w2_r2_scale[n] = u16::from(e_base) << 7;
        let tq = n / 256;
        let rl = n % 256;
        for b in 0..rs2 {
            if !row_blk_nz[b] {
                continue;
            }
            let sc = srow[b];
            let d = i32::from(sc) - i32::from(e_base);
            if (-5..=5).contains(&d) {
                w2_dshifts[(tq * rs2 + b) * 256 + rl] = ((5 - d) << 3) as u8;
            } else {
                is_ovf[n * rs2 + b] = true;
                w2_ovf_blks += 1;
                let c128 = n / 128;
                let local_n = (n % 128) as i32;
                let c0 = blk_c0_live[b];
                let mut cur_q_key: Option<(i32, i32)> = None;
                let mut cur_w = [0.0f32; 64];
                for (offset, &orig_j) in blk_cols[b].iter().enumerate() {
                    let code = extract_mxfp4_nibble(wrow, orig_j, order);
                    if (code & 7) == 0 {
                        continue;
                    }
                    let c_live = c0 + offset;
                    let q_key = ((c_live >> 8) as i32, ((c_live >> 6) & 3) as i32);
                    if cur_q_key != Some(q_key) {
                        if let Some((old_ti, old_q)) = cur_q_key {
                            w2_ovf_by_c128[c128].push(V2W2OvfEntry {
                                local_n,
                                ti: old_ti,
                                q: old_q,
                                w64: cur_w,
                            });
                            cur_w = [0.0f32; 64];
                        }
                        cur_q_key = Some(q_key);
                    }
                    cur_w[c_live & 63] = mxfp4_value_f32(code, sc);
                }
                if let Some((old_ti, old_q)) = cur_q_key {
                    w2_ovf_by_c128[c128].push(V2W2OvfEntry {
                        local_n,
                        ti: old_ti,
                        q: old_q,
                        w64: cur_w,
                    });
                }
            }
        }
    }
    // L1-tiled row-major transpose into `w2_codes_live`: keeps both source rows (`row_even`/`row_odd`)
    // and destination 64-pair tile (`64 * 256 = 16 KiB`) hot in L1 cache while preserving exact
    // byte-for-byte layout and overflow zeroing.
    // TODO(proof #1217): tiled row-major w2 pack writes every (tq, kp, i) entry identically
    // to column-major nibble extraction, zeroing any block marked in `is_ovf`.
    const KP_TILE: usize = 64;
    let n_kp = l_live4 / 2;
    let has_any_ovf = w2_ovf_blks > 0;
    for tq in 0..tiles2 {
        let n0 = tq * 256;
        let tq_dst_base = tq * w2_pairs * 256;
        for kp0 in (0..n_kp).step_by(KP_TILE) {
            let kp1 = (kp0 + KP_TILE).min(n_kp);
            for i in 0..128 {
                let r_even = n0 + 2 * i;
                let r_odd = r_even + 1;
                let row_even = &w2_c[r_even * rb2..(r_even + 1) * rb2];
                let row_odd = &w2_c[r_odd * rb2..(r_odd + 1) * rb2];
                let ovf_even = &is_ovf[r_even * rs2..(r_even + 1) * rs2];
                let ovf_odd = &is_ovf[r_odd * rs2..(r_odd + 1) * rs2];
                for kp in kp0..kp1 {
                    let col0 = aligned_cols[2 * kp];
                    let col1 = aligned_cols[2 * kp + 1];
                    let dst_base = tq_dst_base + kp * 256;
                    if order == NibbleOrder::Interleaved {
                        if let (Some(j0), Some(j1)) = (col0, col1) {
                            if (j0 & 1) == 0 && j1 == j0 + 1 {
                                let b = j0 >> 5;
                                if !has_any_ovf || (!ovf_even[b] && !ovf_odd[b]) {
                                    let m = j0 >> 1;
                                    let ev = row_even[m];
                                    let od = row_odd[m];
                                    w2_codes_live[dst_base + i] = (ev & 0x0F) | ((od & 0x0F) << 4);
                                    w2_codes_live[dst_base + 128 + i] = (ev >> 4) | (od & 0xF0);
                                    continue;
                                }
                            }
                        }
                    }
                    if let Some(j0) = col0 {
                        let b0 = j0 / 32;
                        let c_lo = if !has_any_ovf || !ovf_even[b0] {
                            extract_mxfp4_nibble(row_even, j0, order)
                        } else {
                            0
                        };
                        let c_hi = if !has_any_ovf || !ovf_odd[b0] {
                            extract_mxfp4_nibble(row_odd, j0, order)
                        } else {
                            0
                        };
                        w2_codes_live[dst_base + i] = c_lo | (c_hi << 4);
                    }
                    if let Some(j1) = col1 {
                        let b1 = j1 / 32;
                        let c_lo = if !has_any_ovf || !ovf_even[b1] {
                            extract_mxfp4_nibble(row_even, j1, order)
                        } else {
                            0
                        };
                        let c_hi = if !has_any_ovf || !ovf_odd[b1] {
                            extract_mxfp4_nibble(row_odd, j1, order)
                        } else {
                            0
                        };
                        w2_codes_live[dst_base + 128 + i] = c_lo | (c_hi << 4);
                    }
                }
            }
        }
    }

    Ok(V2Fp8ExpertPacked {
        l_live4: l_live4 as u32,
        l_pad: l_pad as u32,
        tiles_w1: tiles_w1 as u32,
        w2_pairs: w2_pairs as u32,
        w1_codes_fp8,
        w1_dshifts,
        w1_r1_scale,
        w2_codes_live,
        w2_dshifts,
        w2_r2_scale,
        w2_blk_meta,
        w2_ovf_by_c128,
        w2_ovf_blks,
    })
}
