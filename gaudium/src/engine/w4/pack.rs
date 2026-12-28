use super::{
    extract_mxfp4_nibble, mxfp4_value_bf16_bits, NibbleOrder, W4Format, W4TiledExtents,
};
use crate::safetensors::SafetensorsStore;

/// Packed HBM byte offset of `(col, row_in_tile)` inside one expert's tiled MXFP4 code buffer
/// `[256, in_cols / 2, tiles]`.
///
/// Column `col` occupies bytes `[128 * (col & 1) .. +128]` of slice `(col >> 1, tt)`. Within those
/// 128 bytes, byte `row_in_tile >> 1` holds output row `2*b` in the low nibble and `2*b + 1` in
/// the high nibble, so `v_u8_ld_tnsr_b(..., SW_UNPACK | SW_UNPCK_4_TO_8)` unpacks all 256 rows in
/// linear natural order `0..255`.
// TODO(rusty-bends-overhaul): returned byte offset is strictly below `256 * (in_cols / 2) * tiles`
// and `(byte_off, shift)` is a bijection over `(tt, col, row_in_tile)`.
#[inline]
pub const fn mxfp4_tiled_code_pos(
    in_cols: usize,
    tt: usize,
    col: usize,
    row_in_tile: usize,
) -> (usize, u32) {
    let half_cols = in_cols >> 1;
    let slice = (tt * half_cols + (col >> 1)) * 256;
    let col_half = 128 * (col & 1);
    let byte_off = slice + col_half + (row_in_tile >> 1);
    let shift = 4 * ((row_in_tile & 1) as u32);
    (byte_off, shift)
}

/// Packed HBM byte offset of `(blk, row_in_tile)` inside one expert's tiled MXFP4 scale buffer
/// `[256, in_cols / 32, tiles]`.
// TODO(rusty-bends-overhaul): returned byte offset is strictly below `256 * (in_cols / 32) * tiles`
// and is a bijection over `(tt, blk, row_in_tile)`.
#[inline]
pub const fn mxfp4_tiled_scale_pos(
    nblk: usize,
    tt: usize,
    blk: usize,
    row_in_tile: usize,
) -> usize {
    (tt * nblk + blk) * 256 + row_in_tile
}

/// SSE2 16x16 byte transpose in registers (4-stage `unpack{lo,hi}_epi{8,16,32,64}` butterfly).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_16x16_u8(m: &mut [std::arch::x86_64::__m128i; 16]) {
    use std::arch::x86_64::*;
    let mut a = [m[0]; 16];
    let mut k = 0;
    while k < 8 {
        a[k] = _mm_unpacklo_epi8(m[2 * k], m[2 * k + 1]);
        a[8 + k] = _mm_unpackhi_epi8(m[2 * k], m[2 * k + 1]);
        k += 1;
    }
    let mut b = [a[0]; 16];
    for h in [0usize, 8] {
        for j in 0..4 {
            b[h + j] = _mm_unpacklo_epi16(a[h + 2 * j], a[h + 2 * j + 1]);
            b[h + 4 + j] = _mm_unpackhi_epi16(a[h + 2 * j], a[h + 2 * j + 1]);
        }
    }
    let mut c = [b[0]; 16];
    for q in [0usize, 4, 8, 12] {
        for j in 0..2 {
            c[q + j] = _mm_unpacklo_epi32(b[q + 2 * j], b[q + 2 * j + 1]);
            c[q + 2 + j] = _mm_unpackhi_epi32(b[q + 2 * j], b[q + 2 * j + 1]);
        }
    }
    let mut p = 0;
    while p < 16 {
        m[p] = _mm_unpacklo_epi64(c[p], c[p + 1]);
        m[p + 1] = _mm_unpackhi_epi64(c[p], c[p + 1]);
        p += 2;
    }
}

/// Packs one 256-row tile of row-major MXFP4 codes (`[256, rb]`, `rb = in_cols / 2`) into its
/// contiguous tiled HBM slice (`[256, rb]` = `rb` column strips of 128 low-col bytes followed by
/// 128 high-col bytes). Overwrites every byte of `dst_tile` without requiring pre-zeroing.
///
/// On `x86_64`, `NibbleOrder::Interleaved` processes 64-byte (one full cache line) column strips
/// into a 16 KiB L1-hot write-back stack buffer via SSE2 16x16 in-register transposes, then issues
/// one single 16 KiB sequential `copy_from_slice` to `dst_tile`. Keeping all strided stores in
/// L1 stack RAM and streaming strictly sequential bursts to `dst_tile` avoids write-combining /
/// pinned DMA buffer thrashing when packing directly into session `UploadBuffer`s.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to per-nibble `mxfp4_tiled_code_pos`
// for all `rb > 0` and exact coverage of `dst_tile[0..256 * rb]`.
pub fn pack_mxfp4_tile_codes(
    src_tile: &[u8],
    rb: usize,
    order: NibbleOrder,
    dst_tile: &mut [u8],
) -> Result<(), String> {
    let want = 256usize
        .checked_mul(rb)
        .ok_or("MXFP4 tile code byte overflow")?;
    if src_tile.len() != want || dst_tile.len() != want {
        return Err(format!(
            "MXFP4 tile code len mismatch: src={} dst={} want={want}",
            src_tile.len(),
            dst_tile.len()
        ));
    }
    match order {
        NibbleOrder::Interleaved => {
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::*;
                #[repr(align(64))]
                struct ColBuf([[u8; 256]; 64]);
                let mut col_buf = ColBuf([[0u8; 256]; 64]);
                let src_ptr = src_tile.as_ptr();
                let mut cp0 = 0usize;

                // Hot path: 64-byte (full cache line) column strips -> 16 KiB sequential write.
                // SAFETY: SSE2 is baseline x86_64 ABI; every read stays strictly within
                // `src_tile[0..256 * rb]` and every write stays strictly within `col_buf.0`.
                unsafe {
                    let mask_lo = _mm_set1_epi8(0x0F);
                    let mask_hi = _mm_set1_epi8(0xF0u8 as i8);
                    while cp0 + 64 <= rb {
                        let mut bh0 = 0usize;
                        while bh0 < 128 {
                            let row_base = (2 * bh0) * rb + cp0;
                            let mut s = 0usize;
                            while s < 64 {
                                let mut lo_m = [_mm_setzero_si128(); 16];
                                let mut hi_m = [_mm_setzero_si128(); 16];
                                let mut k = 0usize;
                                while k < 16 {
                                    let p_even = src_ptr.add(row_base + (2 * k) * rb + s);
                                    let p_odd = src_ptr.add(row_base + (2 * k + 1) * rb + s);
                                    let ev = _mm_loadu_si128(p_even.cast());
                                    let od = _mm_loadu_si128(p_odd.cast());
                                    let ev_lo = _mm_and_si128(ev, mask_lo);
                                    let od_lo = _mm_and_si128(od, mask_lo);
                                    lo_m[k] = _mm_or_si128(ev_lo, _mm_slli_epi16(od_lo, 4));
                                    let ev_hi = _mm_and_si128(_mm_srli_epi16(ev, 4), mask_lo);
                                    let od_hi = _mm_and_si128(od, mask_hi);
                                    hi_m[k] = _mm_or_si128(ev_hi, od_hi);
                                    k += 1;
                                }
                                transpose_16x16_u8(&mut lo_m);
                                transpose_16x16_u8(&mut hi_m);
                                let mut j = 0usize;
                                while j < 16 {
                                    let dst_row = col_buf.0[s + j].as_mut_ptr();
                                    _mm_storeu_si128(dst_row.add(bh0).cast(), lo_m[j]);
                                    _mm_storeu_si128(dst_row.add(128 + bh0).cast(), hi_m[j]);
                                    j += 1;
                                }
                                s += 16;
                            }
                            bh0 += 16;
                        }
                        dst_tile[cp0 * 256..(cp0 + 64) * 256]
                            .copy_from_slice(col_buf.0.as_flattened());
                        cp0 += 64;
                    }
                    // Remaining 16-byte column strips -> 4 KiB sequential write.
                    while cp0 + 16 <= rb {
                        let mut bh0 = 0usize;
                        while bh0 < 128 {
                            let row_base = (2 * bh0) * rb + cp0;
                            let mut lo_m = [_mm_setzero_si128(); 16];
                            let mut hi_m = [_mm_setzero_si128(); 16];
                            let mut k = 0usize;
                            while k < 16 {
                                let p_even = src_ptr.add(row_base + (2 * k) * rb);
                                let p_odd = src_ptr.add(row_base + (2 * k + 1) * rb);
                                let ev = _mm_loadu_si128(p_even.cast());
                                let od = _mm_loadu_si128(p_odd.cast());
                                let ev_lo = _mm_and_si128(ev, mask_lo);
                                let od_lo = _mm_and_si128(od, mask_lo);
                                lo_m[k] = _mm_or_si128(ev_lo, _mm_slli_epi16(od_lo, 4));
                                let ev_hi = _mm_and_si128(_mm_srli_epi16(ev, 4), mask_lo);
                                let od_hi = _mm_and_si128(od, mask_hi);
                                hi_m[k] = _mm_or_si128(ev_hi, od_hi);
                                k += 1;
                            }
                            transpose_16x16_u8(&mut lo_m);
                            transpose_16x16_u8(&mut hi_m);
                            let mut j = 0usize;
                            while j < 16 {
                                let dst_row = col_buf.0[j].as_mut_ptr();
                                _mm_storeu_si128(dst_row.add(bh0).cast(), lo_m[j]);
                                _mm_storeu_si128(dst_row.add(128 + bh0).cast(), hi_m[j]);
                                j += 1;
                            }
                            bh0 += 16;
                        }
                        dst_tile[cp0 * 256..(cp0 + 16) * 256]
                            .copy_from_slice(col_buf.0[..16].as_flattened());
                        cp0 += 16;
                    }
                }
                let rem = rb - cp0;
                if rem > 0 {
                    for bh in 0..128 {
                        let e0 = (2 * bh) * rb + cp0;
                        let o0 = (2 * bh + 1) * rb + cp0;
                        for j in 0..rem {
                            let b0 = src_tile[e0 + j];
                            let b1 = src_tile[o0 + j];
                            col_buf.0[j][bh] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
                            col_buf.0[j][128 + bh] = (b0 >> 4) | (b1 & 0xF0);
                        }
                    }
                    dst_tile[cp0 * 256..rb * 256]
                        .copy_from_slice(col_buf.0[..rem].as_flattened());
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut lo = [[0u8; 128]; 16];
                let mut hi = [[0u8; 128]; 16];
                let mut cp0 = 0usize;
                while cp0 + 16 <= rb {
                    for bh in 0..128 {
                        let e0 = (2 * bh) * rb + cp0;
                        let o0 = (2 * bh + 1) * rb + cp0;
                        let even: &[u8; 16] = src_tile[e0..e0 + 16].try_into().unwrap();
                        let odd: &[u8; 16] = src_tile[o0..o0 + 16].try_into().unwrap();
                        for j in 0..16 {
                            let b0 = even[j];
                            let b1 = odd[j];
                            lo[j][bh] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
                            hi[j][bh] = (b0 >> 4) | (b1 & 0xF0);
                        }
                    }
                    for j in 0..16 {
                        let base = (cp0 + j) * 256;
                        dst_tile[base..base + 128].copy_from_slice(&lo[j]);
                        dst_tile[base + 128..base + 256].copy_from_slice(&hi[j]);
                    }
                    cp0 += 16;
                }
                let rem = rb - cp0;
                if rem > 0 {
                    for bh in 0..128 {
                        let e0 = (2 * bh) * rb + cp0;
                        let o0 = (2 * bh + 1) * rb + cp0;
                        for j in 0..rem {
                            let b0 = src_tile[e0 + j];
                            let b1 = src_tile[o0 + j];
                            lo[j][bh] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
                            hi[j][bh] = (b0 >> 4) | (b1 & 0xF0);
                        }
                    }
                    for j in 0..rem {
                        let base = (cp0 + j) * 256;
                        dst_tile[base..base + 128].copy_from_slice(&lo[j]);
                        dst_tile[base + 128..base + 256].copy_from_slice(&hi[j]);
                    }
                }
            }
        }
        NibbleOrder::SplitHalf => {
            dst_tile.fill(0);
            let in_cols = rb * 2;
            for r in 0..256 {
                let w_row = &src_tile[r * rb..(r + 1) * rb];
                for col in 0..in_cols {
                    let nib = extract_mxfp4_nibble(w_row, col, NibbleOrder::SplitHalf);
                    let (off, sh) = mxfp4_tiled_code_pos(in_cols, 0, col, r);
                    dst_tile[off] |= nib << sh;
                }
            }
        }
    }
    Ok(())
}

/// Packs one 256-row tile of row-major MXFP4 UE8M0 scales (`[256, rs]`, `rs = in_cols / 32`) into
/// its contiguous tiled HBM slice (`[256, rs]` transposed to `[rs, 256]`), transposing into a 4 KiB
/// L1-hot stack buffer via SSE2 16x16 on `x86_64` and streaming contiguous 4 KiB bursts to `dst_tile`.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to `mxfp4_tiled_scale_pos` for all
// `rs > 0` and exact coverage of `dst_tile[0..256 * rs]`.
pub fn pack_mxfp4_tile_scales(
    src_tile: &[u8],
    rs: usize,
    dst_tile: &mut [u8],
) -> Result<(), String> {
    let want = 256usize
        .checked_mul(rs)
        .ok_or("MXFP4 tile scale byte overflow")?;
    if src_tile.len() != want || dst_tile.len() != want {
        return Err(format!(
            "MXFP4 tile scale len mismatch: src={} dst={} want={want}",
            src_tile.len(),
            dst_tile.len()
        ));
    }
    let mut b0 = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        #[repr(align(64))]
        struct ScaleBuf([[u8; 256]; 16]);
        let mut sbuf = ScaleBuf([[0u8; 256]; 16]);
        let src_ptr = src_tile.as_ptr();
        // SAFETY: SSE2 baseline x86_64 ABI; all offsets stay strictly within `src_tile` and `sbuf`.
        unsafe {
            while b0 + 16 <= rs {
                let mut r0 = 0usize;
                while r0 < 256 {
                    let mut m = [_mm_setzero_si128(); 16];
                    let mut k = 0usize;
                    while k < 16 {
                        m[k] = _mm_loadu_si128(src_ptr.add((r0 + k) * rs + b0).cast());
                        k += 1;
                    }
                    transpose_16x16_u8(&mut m);
                    let mut j = 0usize;
                    while j < 16 {
                        _mm_storeu_si128(sbuf.0[j].as_mut_ptr().add(r0).cast(), m[j]);
                        j += 1;
                    }
                    r0 += 16;
                }
                dst_tile[b0 * 256..(b0 + 16) * 256].copy_from_slice(sbuf.0.as_flattened());
                b0 += 16;
            }
        }
    }
    let mut strip = [[0u8; 256]; 8];
    while b0 + 8 <= rs {
        for r in 0..256 {
            let s0 = r * rs + b0;
            let row: &[u8; 8] = src_tile[s0..s0 + 8].try_into().unwrap();
            for j in 0..8 {
                strip[j][r] = row[j];
            }
        }
        for j in 0..8 {
            let base = (b0 + j) * 256;
            dst_tile[base..base + 256].copy_from_slice(&strip[j]);
        }
        b0 += 8;
    }
    let rem = rs - b0;
    if rem > 0 {
        for r in 0..256 {
            let s0 = r * rs + b0;
            for j in 0..rem {
                strip[j][r] = src_tile[s0 + j];
            }
        }
        for j in 0..rem {
            let base = (b0 + j) * 256;
            dst_tile[base..base + 256].copy_from_slice(&strip[j]);
        }
    }
    Ok(())
}

/// Packs one expert's row-major MXFP4 matrix (`codes: [out_rows, in_cols / 2]`, `scales:
/// [out_rows, in_cols / 32]`) into its tiled HBM destination slices (`dst_codes:
/// [256, in_cols / 2, tiles]`, `dst_scales: [256, in_cols / 32, tiles]`).
pub fn pack_mxfp4_expert_into(
    src_codes: &[u8],
    src_scales: &[u8],
    out_rows: usize,
    in_cols: usize,
    order: NibbleOrder,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<(), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1)?;
    let (rb, rs) = (ext.inner_cols as usize, ext.nblk as usize);
    if src_codes.len() != out_rows * rb || src_scales.len() != out_rows * rs {
        return Err(format!(
            "MXFP4 expert source mismatch: codes={} (need {}), scales={} (need {})",
            src_codes.len(),
            out_rows * rb,
            src_scales.len(),
            out_rows * rs
        ));
    }
    if dst_codes.len() != ext.code_bytes as usize || dst_scales.len() != ext.scale_bytes as usize {
        return Err(format!(
            "MXFP4 expert dst mismatch: codes={} (need {}), scales={} (need {})",
            dst_codes.len(),
            ext.code_bytes,
            dst_scales.len(),
            ext.scale_bytes
        ));
    }
    let tiles = ext.tiles as usize;
    let tc = 256 * rb;
    let ts = 256 * rs;
    for tt in 0..tiles {
        pack_mxfp4_tile_codes(
            &src_codes[tt * tc..(tt + 1) * tc],
            rb,
            order,
            &mut dst_codes[tt * tc..(tt + 1) * tc],
        )?;
        pack_mxfp4_tile_scales(
            &src_scales[tt * ts..(tt + 1) * ts],
            rs,
            &mut dst_scales[tt * ts..(tt + 1) * ts],
        )?;
    }
    Ok(())
}

/// Packs one expert stored as GGUF `MXFP4` blocks (17 bytes per 32 weights: 1 UE8M0 scale byte +
/// 16 split-half code bytes) into the shared tiled HBM layout.
pub fn pack_mxfp4_gguf_expert_into(
    gguf_blocks: &[u8],
    out_rows: usize,
    in_cols: usize,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<(), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1)?;
    let rs = ext.nblk as usize;
    let row_block_bytes = rs * 17;
    if gguf_blocks.len() != out_rows * row_block_bytes {
        return Err(format!(
            "GGUF MXFP4 source length {} != expected {} for [{out_rows}, {in_cols}]",
            gguf_blocks.len(),
            out_rows * row_block_bytes
        ));
    }
    let mut flat_codes = vec![0u8; out_rows * ext.inner_cols as usize];
    let mut flat_scales = vec![0u8; out_rows * rs];
    for r in 0..out_rows {
        let row_src = &gguf_blocks[r * row_block_bytes..(r + 1) * row_block_bytes];
        let row_c = &mut flat_codes[r * ext.inner_cols as usize..(r + 1) * ext.inner_cols as usize];
        let row_s = &mut flat_scales[r * rs..(r + 1) * rs];
        for b in 0..rs {
            let blk = &row_src[b * 17..(b + 1) * 17];
            row_s[b] = blk[0];
            row_c[b * 16..(b + 1) * 16].copy_from_slice(&blk[1..17]);
        }
    }
    pack_mxfp4_expert_into(
        &flat_codes,
        &flat_scales,
        out_rows,
        in_cols,
        NibbleOrder::SplitHalf,
        dst_codes,
        dst_scales,
    )
}

/// Loads and packs `experts` per-expert MXFP4 safetensors from `store` into the shared tiled HBM
/// pools `[256, in_cols / 2, tiles, experts]` (`U8`) and `[256, in_cols / 32, tiles, experts]`
/// (`U8`).
///
/// `name_fn(e)` returns `(code_tensor_name, scale_tensor_name)` for expert `e`, e.g.
/// `("layers.5.experts.0.w1.weight", "layers.5.experts.0.w1.weight_scale")`.
/// Validates dtype (`U8` for both), exact `[out_rows, in_cols / 2]` and `[out_rows, in_cols / 32]`
/// shapes, and exact mapped byte lengths fail-closed before reading any bytes.
pub fn pack_mxfp4_safetensors_experts<F>(
    store: &SafetensorsStore,
    experts: usize,
    out_rows: usize,
    in_cols: usize,
    name_fn: F,
) -> Result<(Vec<u8>, Vec<u8>, W4TiledExtents), String>
where
    F: Fn(usize) -> (String, String),
{
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, experts as u64)?;
    let rb = ext.inner_cols;
    let rs = ext.nblk;
    let mut slices: Vec<(&[u8], &[u8])> = Vec::with_capacity(experts);
    for e in 0..experts {
        let (c_name, s_name) = name_fn(e);
        let c_meta = store
            .get(&c_name)
            .map_err(|err| format!("missing MXFP4 codes tensor '{c_name}': {err}"))?;
        let s_meta = store
            .get(&s_name)
            .map_err(|err| format!("missing MXFP4 scale tensor '{s_name}': {err}"))?;
        if c_meta.dtype != "U8" || c_meta.shape != [out_rows as u64, rb] {
            return Err(format!(
                "MXFP4 codes tensor '{c_name}' is {} {:?}, expected U8 [{out_rows}, {rb}]",
                c_meta.dtype, c_meta.shape
            ));
        }
        if s_meta.dtype != "U8" || s_meta.shape != [out_rows as u64, rs] {
            return Err(format!(
                "MXFP4 scale tensor '{s_name}' is {} {:?}, expected U8 [{out_rows}, {rs}]",
                s_meta.dtype, s_meta.shape
            ));
        }
        let c_bytes = store
            .tensor_bytes(&c_name)
            .map_err(|err| format!("read '{c_name}': {err}"))?
            .ok_or_else(|| format!("MXFP4 codes tensor '{c_name}' is not mapped"))?;
        let s_bytes = store
            .tensor_bytes(&s_name)
            .map_err(|err| format!("read '{s_name}': {err}"))?
            .ok_or_else(|| format!("MXFP4 scale tensor '{s_name}' is not mapped"))?;
        let want_c = out_rows * rb as usize;
        let want_s = out_rows * rs as usize;
        if c_bytes.len() != want_c || s_bytes.len() != want_s {
            return Err(format!(
                "MXFP4 expert {e} byte size mismatch: codes={} (need {want_c}), scales={} (need {want_s})",
                c_bytes.len(),
                s_bytes.len()
            ));
        }
        slices.push((c_bytes, s_bytes));
    }

    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    let mut codes = vec![0u8; ext.code_bytes as usize];
    let mut scales = vec![0u8; ext.scale_bytes as usize];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 32);
    let per = experts.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for (chunk_idx, (c_chunk, s_chunk)) in codes
            .chunks_mut(per * exp_c)
            .zip(scales.chunks_mut(per * exp_s))
            .enumerate()
        {
            let e0 = chunk_idx * per;
            let cnt = c_chunk.len() / exp_c;
            let src = &slices[e0..e0 + cnt];
            handles.push(sc.spawn(move || -> Result<(), String> {
                for (le, &(sc_bytes, ss_bytes)) in src.iter().enumerate() {
                    pack_mxfp4_expert_into(
                        sc_bytes,
                        ss_bytes,
                        out_rows,
                        in_cols,
                        NibbleOrder::Interleaved,
                        &mut c_chunk[le * exp_c..(le + 1) * exp_c],
                        &mut s_chunk[le * exp_s..(le + 1) * exp_s],
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| "MXFP4 safetensors packer thread panicked".to_string())??;
        }
        Ok::<(), String>(())
    })?;
    Ok((codes, scales, ext))
}

/// Loads and packs a single stacked `[experts, out_rows, in_cols / 2]` + `[experts, out_rows,
/// in_cols / 32]` MXFP4 pair from raw slices into the shared tiled HBM layout.
pub fn pack_mxfp4_stacked(
    src_codes: &[u8],
    src_scales: &[u8],
    experts: usize,
    out_rows: usize,
    in_cols: usize,
    order: NibbleOrder,
) -> Result<(Vec<u8>, Vec<u8>, W4TiledExtents), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, experts as u64)?;
    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    if src_codes.len() != ext.code_bytes as usize || src_scales.len() != ext.scale_bytes as usize {
        return Err(format!(
            "stacked MXFP4 length mismatch: codes={} (need {}), scales={} (need {})",
            src_codes.len(),
            ext.code_bytes,
            src_scales.len(),
            ext.scale_bytes
        ));
    }
    let mut dst_codes = vec![0u8; ext.code_bytes as usize];
    let mut dst_scales = vec![0u8; ext.scale_bytes as usize];
    for e in 0..experts {
        pack_mxfp4_expert_into(
            &src_codes[e * exp_c..(e + 1) * exp_c],
            &src_scales[e * exp_s..(e + 1) * exp_s],
            out_rows,
            in_cols,
            order,
            &mut dst_codes[e * exp_c..(e + 1) * exp_c],
            &mut dst_scales[e * exp_s..(e + 1) * exp_s],
        )?;
    }
    Ok((dst_codes, dst_scales, ext))
}

/// Host reference matching `kernels/tpc/mxfp4_deq_gaudi2.c`: unpacks one expert `e` from the
/// tiled MXFP4 pools (`[256, K/2, tiles, E]`, `[256, K/32, tiles, E]`) into dense `BLayout::Kn`
/// BF16 `[N, K]` (column-0-fastest: `out[col * N + row]`).
pub fn unpack_tiled_mxfp4_to_kn_bf16(
    codes: &[u8],
    scales: &[u8],
    ext: W4TiledExtents,
    expert: usize,
) -> Result<Vec<u16>, String> {
    if ext.format != W4Format::MXFP4 {
        return Err("unpack_tiled_mxfp4_to_kn_bf16 requires W4Format::MXFP4".into());
    }
    if expert >= ext.experts as usize {
        return Err(format!("expert {expert} out of range {}", ext.experts));
    }
    if codes.len() != ext.code_bytes as usize || scales.len() != ext.scale_bytes as usize {
        return Err("tiled MXFP4 buffer size mismatch".into());
    }
    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    let c_e = &codes[expert * exp_c..(expert + 1) * exp_c];
    let s_e = &scales[expert * exp_s..(expert + 1) * exp_s];
    let n = ext.out_rows() as usize;
    let k = ext.in_cols as usize;
    let nblk = ext.nblk as usize;
    let tiles = ext.tiles as usize;
    let mut out = vec![0u16; k * n];
    for tt in 0..tiles {
        for blk in 0..nblk {
            let s_off = mxfp4_tiled_scale_pos(nblk, tt, blk, 0);
            let s_vec = &s_e[s_off..s_off + 256];
            for c in 0..32 {
                let col = blk * 32 + c;
                let (c_off, _) = mxfp4_tiled_code_pos(k, tt, col, 0);
                let c_half = &c_e[c_off..c_off + 128];
                let dst = &mut out[col * n + tt * 256..col * n + (tt + 1) * 256];
                for pair in 0..128 {
                    let byte = c_half[pair];
                    let r0 = 2 * pair;
                    let r1 = r0 + 1;
                    dst[r0] = mxfp4_value_bf16_bits(byte & 0x0F, s_vec[r0]);
                    dst[r1] = mxfp4_value_bf16_bits(byte >> 4, s_vec[r1]);
                }
            }
        }
    }
    Ok(out)
}
