//! Where a code and a scale lie in a tile, and the packers of one tile (plain, SSE2 and assembly).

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
#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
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

#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
fn pack_mxfp4_tile_codes_interleaved_sse2_cargo(
    src_tile: &[u8],
    rb: usize,
    dst_tile: &mut [u8],
) -> usize {
    use std::arch::x86_64::*;
    #[repr(align(64))]
    struct ColBuf([[u8; 256]; 64]);
    let mut col_buf = ColBuf([[0u8; 256]; 64]);
    let src_ptr = src_tile.as_ptr();
    let mut cp0 = 0usize;

    // Hot path: 64-byte (full cache line) column strips -> 16 KiB sequential write.
    // SAFETY: SSE2 is baseline x86_64 ABI; caller verified `src_tile.len() == 256 * rb` and
    // `dst_tile.len() == 256 * rb`, so every read stays strictly within `src_tile[0..256 * rb]`
    // and every write stays strictly within `col_buf.0`.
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
            dst_tile[cp0 * 256..(cp0 + 64) * 256].copy_from_slice(col_buf.0.as_flattened());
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
            dst_tile[cp0 * 256..(cp0 + 16) * 256].copy_from_slice(col_buf.0[..16].as_flattened());
            cp0 += 16;
        }
    }
    cp0
}

#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
fn pack_mxfp4_tile_scales_sse2_cargo(src_tile: &[u8], rs: usize, dst_tile: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    #[repr(align(64))]
    struct ScaleBuf([[u8; 256]; 16]);
    let mut sbuf = ScaleBuf([[0u8; 256]; 16]);
    let src_ptr = src_tile.as_ptr();
    let mut b0 = 0usize;
    // SAFETY: SSE2 baseline x86_64 ABI; caller verified `src_tile.len() == 256 * rs` and
    // `dst_tile.len() == 256 * rs`, so all offsets stay strictly within `src_tile` and `sbuf`.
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
    b0
}

#[cfg(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
))]
unsafe extern "C" {
    fn gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2(
        src_tile: *const u8,
        rb: usize,
        dst_tile: *mut u8,
    );
    fn gaudium_w4_pack_mxfp4_tile_scales_sse2(src_tile: *const u8, rs: usize, dst_tile: *mut u8);
}

/// Shared portable scalar packer for interleaved MXFP4 tile codes from column pair `start_cp` to
/// `rb`. Used both as the non-x86_64 fallback (`start_cp = 0`) and for `< 16` odd tails after the
/// SSE2 strips.
pub(super) fn pack_mxfp4_tile_codes_interleaved_scalar_from(
    src_tile: &[u8],
    rb: usize,
    start_cp: usize,
    dst_tile: &mut [u8],
) {
    let mut strip = [[0u8; 256]; 16];
    let mut cp0 = start_cp;
    while cp0 < rb {
        let width = (rb - cp0).min(16);
        for bh in 0..128 {
            let e0 = (2 * bh) * rb + cp0;
            let o0 = (2 * bh + 1) * rb + cp0;
            for j in 0..width {
                let b0 = src_tile[e0 + j];
                let b1 = src_tile[o0 + j];
                strip[j][bh] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
                strip[j][128 + bh] = (b0 >> 4) | (b1 & 0xF0);
            }
        }
        for j in 0..width {
            let base = (cp0 + j) * 256;
            dst_tile[base..base + 256].copy_from_slice(&strip[j]);
        }
        cp0 += width;
    }
}

/// Shared portable scalar packer for MXFP4 tile scales from scale block `start_b` to `rs`.
/// Used both as the non-x86_64 fallback (`start_b = 0`) and for `< 16` odd tails after the
/// SSE2 strips.
pub(super) fn pack_mxfp4_tile_scales_scalar_from(
    src_tile: &[u8],
    rs: usize,
    start_b: usize,
    dst_tile: &mut [u8],
) {
    let mut strip = [[0u8; 256]; 8];
    let mut b0 = start_b;
    while b0 < rs {
        let width = (rs - b0).min(8);
        for r in 0..256 {
            let s0 = r * rs + b0;
            for j in 0..width {
                strip[j][r] = src_tile[s0 + j];
            }
        }
        for j in 0..width {
            let base = (b0 + j) * 256;
            dst_tile[base..base + 256].copy_from_slice(&strip[j]);
        }
        b0 += width;
    }
}

/// Validates `[256, rb]` interleaved MXFP4 code tile slices and packs into tiled HBM layout.
/// Overwrites every byte of `dst_tile` without requiring pre-zeroing.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to per-nibble `mxfp4_tiled_code_pos`
// for all `rb` with `256 * rb <= usize::MAX` and exact coverage of `dst_tile[0..256 * rb]`.
pub(crate) fn pack_mxfp4_tile_codes_interleaved(
    src_tile: &[u8],
    rb: usize,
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
    let cp0 = {
        #[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
        {
            pack_mxfp4_tile_codes_interleaved_sse2_cargo(src_tile, rb, dst_tile)
        }
        #[cfg(all(
            feature = "openrattle-native",
            target_os = "linux",
            target_arch = "x86_64"
        ))]
        {
            if rb >= 16 {
                // TODO(rusty-bends-overhaul): assembly reads only `src_tile[0..256 * rb]` and
                // writes only `dst_tile[0..256 * (rb & !15)]` with SSE2 baseline instructions.
                // SAFETY: `src_tile` and `dst_tile` are non-overlapping slices of exact length
                // `256 * rb` with no overflow; the leaf handles arbitrary alignment.
                unsafe {
                    gaudium_w4_pack_mxfp4_tile_codes_interleaved_sse2(
                        src_tile.as_ptr(),
                        rb,
                        dst_tile.as_mut_ptr(),
                    );
                }
                rb & !15
            } else {
                0
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(feature = "openrattle-native")),
            all(
                feature = "openrattle-native",
                target_os = "linux",
                target_arch = "x86_64"
            )
        )))]
        {
            0
        }
    };
    if cp0 < rb {
        pack_mxfp4_tile_codes_interleaved_scalar_from(src_tile, rb, cp0, dst_tile);
    }
    Ok(())
}

/// Validates `[256, rb]` split-half (GGUF) MXFP4 code tile slices and packs into tiled HBM layout.
/// Overwrites every byte of `dst_tile` without requiring pre-zeroing.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to per-nibble `mxfp4_tiled_code_pos`
// for all `rb % 16 == 0` and exact coverage of `dst_tile[0..256 * rb]`.
pub(crate) fn pack_mxfp4_tile_codes_split_half(
    src_tile: &[u8],
    rb: usize,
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
    if rb % 16 != 0 {
        return Err(format!(
            "MXFP4 split-half tile row bytes {rb} must be a multiple of 16"
        ));
    }
    dst_tile.fill(0);
    let in_cols = rb * 2;
    for r in 0..256 {
        let w_row = &src_tile[r * rb..(r + 1) * rb];
        for col in 0..in_cols {
            let blk = col >> 5;
            let in_blk = col & 31;
            let byte = w_row[blk * 16 + (in_blk & 15)];
            let nib = if in_blk < 16 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let (off, sh) = mxfp4_tiled_code_pos(in_cols, 0, col, r);
            dst_tile[off] |= nib << sh;
        }
    }
    Ok(())
}

/// Packs one 256-row tile of row-major MXFP4 UE8M0 scales (`[256, rs]`, `rs = in_cols / 32`) into
/// its contiguous tiled HBM slice (`[256, rs]` transposed to `[rs, 256]`), transposing into a 4 KiB
/// L1-hot stack buffer via SSE2 16x16 on `x86_64` and streaming contiguous 4 KiB bursts to `dst_tile`.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to `mxfp4_tiled_scale_pos` for all
// `rs` with `256 * rs <= usize::MAX` and exact coverage of `dst_tile[0..256 * rs]`.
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
    let b0 = {
        #[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
        {
            pack_mxfp4_tile_scales_sse2_cargo(src_tile, rs, dst_tile)
        }
        #[cfg(all(
            feature = "openrattle-native",
            target_os = "linux",
            target_arch = "x86_64"
        ))]
        {
            if rs >= 16 {
                // TODO(rusty-bends-overhaul): assembly reads only `src_tile[0..256 * rs]` and
                // writes only `dst_tile[0..256 * (rs & !15)]` with SSE2 baseline instructions.
                // SAFETY: `src_tile` and `dst_tile` are non-overlapping slices of exact length
                // `256 * rs` with no overflow; the leaf handles arbitrary alignment.
                unsafe {
                    gaudium_w4_pack_mxfp4_tile_scales_sse2(
                        src_tile.as_ptr(),
                        rs,
                        dst_tile.as_mut_ptr(),
                    );
                }
                rs & !15
            } else {
                0
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(feature = "openrattle-native")),
            all(
                feature = "openrattle-native",
                target_os = "linux",
                target_arch = "x86_64"
            )
        )))]
        {
            0
        }
    };
    if b0 < rs {
        pack_mxfp4_tile_scales_scalar_from(src_tile, rs, b0, dst_tile);
    }
    Ok(())
}
