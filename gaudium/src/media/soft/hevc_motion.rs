//! Sample interpolation and weighted prediction for ITU-T H.265 (HEVC) progressive 4:2:0
//! pictures (8-bit and 10-bit, `high_precision_offsets_enabled_flag == 0`).
//!
//! Covers ITU-T Rec. H.265 (V11, 01/2026) clauses 7.4.3.2.1 (Eqs. 7-31, 7-32), 7.4.7.3,
//! 8.5.3.3.3.1, 8.5.3.3.3.2, 8.5.3.3.3.3, 8.5.3.3.4.2, and 8.5.3.3.4.3.

#![forbid(unsafe_code)]

use super::{Plane, Sample};

/// Bias subtracted from 14-bit intermediate `predSamplesLX` values returned by [`luma`] and
/// [`chroma`] and added back by [`plain_one`], [`plain_two`], [`weighted_one`], and
/// [`weighted_two`].
///
/// ITU-T H.265 Clause 8.5.3.3.3.2 Eq. (8-234) at `(xFrac, yFrac) = (2, 2)` can reach `33_247` in
/// 10-bit (`33_150` in 8-bit) with minimum `-16_880`. Subtracting `PRED_BIAS` (`1 << 13`) maps
/// every valid 8-bit and 10-bit luma and chroma intermediate strictly inside `i16`
/// (`-25_072..=25_055`) with zero saturation or loss of precision.
pub const PRED_BIAS: i32 = 1 << 13;

/// How one prediction is weighted. `weight` is LumaWeightLX or ChromaWeightLX, -127..=255.
/// `offset` is luma_offset_lX or ChromaOffsetLX, -128..=127, BEFORE the shift by WpOffsetBdShift:
/// the shift by the bit depth (8-268, 8-269, 8-273, 8-274) belongs in here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub weight: i32,
    pub offset: i32,
}

const LUMA_PATCH_STRIDE: usize = 71;
const CHROMA_PATCH_STRIDE: usize = 35;

/// 4-tap chroma interpolation filters for eighth-sample phases 1..=7 (Eqs. 8-241..8-261),
/// applied at tap offsets -1..=2.
const CHROMA_FILTER: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

// TODO(rusty-bends-overhaul): clip_coord(c, len) returns an index strictly less than len for every len > 0, ensuring no plane read accesses outside 0..width or 0..height.
#[inline]
fn clip_coord(c: i64, len: usize) -> usize {
    if c <= 0 {
        0
    } else {
        let max = (len - 1) as i64;
        if c >= max {
            len - 1
        } else {
            c as usize
        }
    }
}

#[inline]
fn max_sample_value(depth: u32) -> i32 {
    let d = depth.clamp(1, 16);
    (1i32 << d) - 1
}

#[inline]
fn is_interior(rx0: i64, ry0: i64, pw: usize, ph: usize, width: usize, height: usize) -> bool {
    rx0 >= 0 && ry0 >= 0 && rx0 + pw as i64 <= width as i64 && ry0 + ph as i64 <= height as i64
}

fn fill_patch<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    pw: usize,
    ph: usize,
    patch: &mut [S],
    patch_stride: usize,
) {
    let mut cx = [0usize; LUMA_PATCH_STRIDE];
    for x in 0..pw {
        cx[x] = clip_coord(rx0 + x as i64, from.width);
    }
    for y in 0..ph {
        let ry = clip_coord(ry0 + y as i64, from.height);
        let src_row = &from.data[ry * from.stride..ry * from.stride + from.width];
        let dst_row = &mut patch[y * patch_stride..y * patch_stride + pw];
        for x in 0..pw {
            dst_row[x] = src_row[cx[x]];
        }
    }
}

#[inline(always)]
fn luma_fir_p1(s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32) -> i32 {
    (s6 - s0) + 4 * s1 - 10 * s2 + 58 * s3 + 17 * s4 - 5 * s5
}

#[inline(always)]
fn luma_fir_p2(s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32) -> i32 {
    40 * (s3 + s4) - 11 * (s2 + s5) + 4 * (s1 + s6) - (s0 + s7)
}

#[inline(always)]
fn luma_fir_p3(s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32) -> i32 {
    (s1 - s7) - 5 * s2 + 17 * s3 + 58 * s4 - 10 * s5 + 4 * s6
}

fn luma_whole_inner<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    shift3: u32,
    to: &mut [i16],
    stride: usize,
) {
    match shift3 {
        6 => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    d[x] = ((s[x].get() << 6) - PRED_BIAS) as i16;
                }
            }
        }
        4 => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    d[x] = ((s[x].get() << 4) - PRED_BIAS) as i16;
                }
            }
        }
        sh => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    d[x] = ((s[x].get() << sh) - PRED_BIAS) as i16;
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
fn luma_whole_edge<S: Sample>(
    from: &Plane<S>,
    x_int: i64,
    y_int: i64,
    w: usize,
    h: usize,
    shift3: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut cx = [0usize; 64];
    for x in 0..w {
        cx[x] = clip_coord(x_int + x as i64, from.width);
    }
    for y in 0..h {
        let ry = clip_coord(y_int + y as i64, from.height);
        let src_row = &from.data[ry * from.stride..ry * from.stride + from.width];
        let dst = &mut to[y * stride..y * stride + w];
        for x in 0..w {
            dst[x] = ((src_row[cx[x]].get() << shift3) - PRED_BIAS) as i16;
        }
    }
}

fn luma_horiz_rows_s<S: Sample, const SHIFT: u32>(
    src: &[S],
    src_stride: usize,
    w: usize,
    rows: usize,
    x_frac: usize,
    to: &mut [i16],
    stride: usize,
) {
    match x_frac {
        1 => {
            for y in 0..rows {
                let s = &src[y * src_stride..y * src_stride + w + 7];
                let (s0, s1, s2, s3, s4, s5, s6) = (
                    &s[0..w],
                    &s[1..w + 1],
                    &s[2..w + 2],
                    &s[3..w + 3],
                    &s[4..w + 4],
                    &s[5..w + 5],
                    &s[6..w + 6],
                );
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p1(
                        s0[x].get(),
                        s1[x].get(),
                        s2[x].get(),
                        s3[x].get(),
                        s4[x].get(),
                        s5[x].get(),
                        s6[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
        2 => {
            for y in 0..rows {
                let s = &src[y * src_stride..y * src_stride + w + 7];
                let (s0, s1, s2, s3, s4, s5, s6, s7) = (
                    &s[0..w],
                    &s[1..w + 1],
                    &s[2..w + 2],
                    &s[3..w + 3],
                    &s[4..w + 4],
                    &s[5..w + 5],
                    &s[6..w + 6],
                    &s[7..w + 7],
                );
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p2(
                        s0[x].get(),
                        s1[x].get(),
                        s2[x].get(),
                        s3[x].get(),
                        s4[x].get(),
                        s5[x].get(),
                        s6[x].get(),
                        s7[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
        _ => {
            for y in 0..rows {
                let s = &src[y * src_stride..y * src_stride + w + 7];
                let (s1, s2, s3, s4, s5, s6, s7) = (
                    &s[1..w + 1],
                    &s[2..w + 2],
                    &s[3..w + 3],
                    &s[4..w + 4],
                    &s[5..w + 5],
                    &s[6..w + 6],
                    &s[7..w + 7],
                );
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p3(
                        s1[x].get(),
                        s2[x].get(),
                        s3[x].get(),
                        s4[x].get(),
                        s5[x].get(),
                        s6[x].get(),
                        s7[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
    }
}

fn luma_horiz_rows<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    rows: usize,
    x_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    match shift1 {
        0 => luma_horiz_rows_s::<S, 0>(src, src_stride, w, rows, x_frac, to, stride),
        2 => luma_horiz_rows_s::<S, 2>(src, src_stride, w, rows, x_frac, to, stride),
        4 => luma_horiz_rows_s::<S, 4>(src, src_stride, w, rows, x_frac, to, stride),
        1 => luma_horiz_rows_s::<S, 1>(src, src_stride, w, rows, x_frac, to, stride),
        _ => luma_horiz_rows_s::<S, 3>(src, src_stride, w, rows, x_frac, to, stride),
    }
}

fn luma_vert_rows_s<S: Sample, const SHIFT: u32>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    y_frac: usize,
    to: &mut [i16],
    stride: usize,
) {
    match y_frac {
        1 => {
            for y in 0..h {
                let r0 = &src[y * src_stride..y * src_stride + w];
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + w];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + w];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + w];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + w];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + w];
                let r6 = &src[(y + 6) * src_stride..(y + 6) * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p1(
                        r0[x].get(),
                        r1[x].get(),
                        r2[x].get(),
                        r3[x].get(),
                        r4[x].get(),
                        r5[x].get(),
                        r6[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
        2 => {
            for y in 0..h {
                let r0 = &src[y * src_stride..y * src_stride + w];
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + w];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + w];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + w];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + w];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + w];
                let r6 = &src[(y + 6) * src_stride..(y + 6) * src_stride + w];
                let r7 = &src[(y + 7) * src_stride..(y + 7) * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p2(
                        r0[x].get(),
                        r1[x].get(),
                        r2[x].get(),
                        r3[x].get(),
                        r4[x].get(),
                        r5[x].get(),
                        r6[x].get(),
                        r7[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
        _ => {
            for y in 0..h {
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + w];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + w];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + w];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + w];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + w];
                let r6 = &src[(y + 6) * src_stride..(y + 6) * src_stride + w];
                let r7 = &src[(y + 7) * src_stride..(y + 7) * src_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p3(
                        r1[x].get(),
                        r2[x].get(),
                        r3[x].get(),
                        r4[x].get(),
                        r5[x].get(),
                        r6[x].get(),
                        r7[x].get(),
                    );
                    d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
                }
            }
        }
    }
}

fn luma_vert_rows<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    match shift1 {
        0 => luma_vert_rows_s::<S, 0>(src, src_stride, w, h, y_frac, to, stride),
        2 => luma_vert_rows_s::<S, 2>(src, src_stride, w, h, y_frac, to, stride),
        4 => luma_vert_rows_s::<S, 4>(src, src_stride, w, h, y_frac, to, stride),
        1 => luma_vert_rows_s::<S, 1>(src, src_stride, w, h, y_frac, to, stride),
        _ => luma_vert_rows_s::<S, 3>(src, src_stride, w, h, y_frac, to, stride),
    }
}

fn luma_vert_i16_rows(
    tmp: &[i16],
    tmp_stride: usize,
    w: usize,
    h: usize,
    y_frac: usize,
    to: &mut [i16],
    stride: usize,
) {
    match y_frac {
        1 => {
            for y in 0..h {
                let r0 = &tmp[y * tmp_stride..y * tmp_stride + w];
                let r1 = &tmp[(y + 1) * tmp_stride..(y + 1) * tmp_stride + w];
                let r2 = &tmp[(y + 2) * tmp_stride..(y + 2) * tmp_stride + w];
                let r3 = &tmp[(y + 3) * tmp_stride..(y + 3) * tmp_stride + w];
                let r4 = &tmp[(y + 4) * tmp_stride..(y + 4) * tmp_stride + w];
                let r5 = &tmp[(y + 5) * tmp_stride..(y + 5) * tmp_stride + w];
                let r6 = &tmp[(y + 6) * tmp_stride..(y + 6) * tmp_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p1(
                        i32::from(r0[x]),
                        i32::from(r1[x]),
                        i32::from(r2[x]),
                        i32::from(r3[x]),
                        i32::from(r4[x]),
                        i32::from(r5[x]),
                        i32::from(r6[x]),
                    );
                    d[x] = (sum >> 6) as i16;
                }
            }
        }
        2 => {
            for y in 0..h {
                let r0 = &tmp[y * tmp_stride..y * tmp_stride + w];
                let r1 = &tmp[(y + 1) * tmp_stride..(y + 1) * tmp_stride + w];
                let r2 = &tmp[(y + 2) * tmp_stride..(y + 2) * tmp_stride + w];
                let r3 = &tmp[(y + 3) * tmp_stride..(y + 3) * tmp_stride + w];
                let r4 = &tmp[(y + 4) * tmp_stride..(y + 4) * tmp_stride + w];
                let r5 = &tmp[(y + 5) * tmp_stride..(y + 5) * tmp_stride + w];
                let r6 = &tmp[(y + 6) * tmp_stride..(y + 6) * tmp_stride + w];
                let r7 = &tmp[(y + 7) * tmp_stride..(y + 7) * tmp_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p2(
                        i32::from(r0[x]),
                        i32::from(r1[x]),
                        i32::from(r2[x]),
                        i32::from(r3[x]),
                        i32::from(r4[x]),
                        i32::from(r5[x]),
                        i32::from(r6[x]),
                        i32::from(r7[x]),
                    );
                    d[x] = (sum >> 6) as i16;
                }
            }
        }
        _ => {
            for y in 0..h {
                let r1 = &tmp[(y + 1) * tmp_stride..(y + 1) * tmp_stride + w];
                let r2 = &tmp[(y + 2) * tmp_stride..(y + 2) * tmp_stride + w];
                let r3 = &tmp[(y + 3) * tmp_stride..(y + 3) * tmp_stride + w];
                let r4 = &tmp[(y + 4) * tmp_stride..(y + 4) * tmp_stride + w];
                let r5 = &tmp[(y + 5) * tmp_stride..(y + 5) * tmp_stride + w];
                let r6 = &tmp[(y + 6) * tmp_stride..(y + 6) * tmp_stride + w];
                let r7 = &tmp[(y + 7) * tmp_stride..(y + 7) * tmp_stride + w];
                let d = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    let sum = luma_fir_p3(
                        i32::from(r1[x]),
                        i32::from(r2[x]),
                        i32::from(r3[x]),
                        i32::from(r4[x]),
                        i32::from(r5[x]),
                        i32::from(r6[x]),
                        i32::from(r7[x]),
                    );
                    d[x] = (sum >> 6) as i16;
                }
            }
        }
    }
}

fn luma_2d_inner<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    x_frac: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut tmp = [0i16; 71 * 64];
    luma_horiz_rows(src, src_stride, w, h + 7, x_frac, shift1, &mut tmp, w);
    luma_vert_i16_rows(&tmp, w, w, h, y_frac, to, stride);
}

#[cold]
#[inline(never)]
fn luma_horiz_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    x_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); LUMA_PATCH_STRIDE * 64];
    fill_patch(from, rx0, ry0, w + 7, h, &mut patch, LUMA_PATCH_STRIDE);
    luma_horiz_rows(&patch, LUMA_PATCH_STRIDE, w, h, x_frac, shift1, to, stride);
}

#[cold]
#[inline(never)]
fn luma_vert_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); LUMA_PATCH_STRIDE * 71];
    fill_patch(from, rx0, ry0, w, h + 7, &mut patch, LUMA_PATCH_STRIDE);
    luma_vert_rows(&patch, LUMA_PATCH_STRIDE, w, h, y_frac, shift1, to, stride);
}

#[cold]
#[inline(never)]
fn luma_2d_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    x_frac: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); LUMA_PATCH_STRIDE * 71];
    fill_patch(from, rx0, ry0, w + 7, h + 7, &mut patch, LUMA_PATCH_STRIDE);
    luma_2d_inner(&patch, LUMA_PATCH_STRIDE, w, h, x_frac, y_frac, shift1, to, stride);
}

/// Clauses 8.5.3.3.3.1 (positions) and 8.5.3.3.3.2 (luma samples): `predSamplesLX - PRED_BIAS`.
/// `at`: x and y of the block's first sample in the reference picture, in quarter samples, vector already
/// added: xInt = at[0] >> 2, xFrac = at[0] & 3. Any `i32` in -2^20..2^20 can come, also far outside of the picture.
/// `size`: width and height, each a multiple of 4 from 4 to 64 (12, 24 and 48 come too).
/// `depth`: 8 or 10.
/// `to`: the block's first biased value (`predSamplesLX - PRED_BIAS`) is `to[0]`, rows are `stride`
/// apart; nothing else in it may change.
pub fn luma<S: Sample>(
    from: &Plane<S>,
    at: [i32; 2],
    size: [usize; 2],
    depth: u32,
    to: &mut [i16],
    stride: usize,
) {
    let [w, h] = size;
    if w == 0 || h == 0 || from.width == 0 || from.height == 0 {
        return;
    }
    debug_assert!(w <= 64 && h <= 64 && w % 4 == 0 && h % 4 == 0);

    let x_int = i64::from(at[0] >> 2);
    let y_int = i64::from(at[1] >> 2);
    let x_frac = (at[0] & 3) as usize;
    let y_frac = (at[1] & 3) as usize;

    let shift1 = depth.saturating_sub(8).min(4);
    let shift3 = 14u32.saturating_sub(depth).max(2);

    match (x_frac, y_frac) {
        (0, 0) => {
            if is_interior(x_int, y_int, w, h, from.width, from.height) {
                let off = y_int as usize * from.stride + x_int as usize;
                luma_whole_inner(&from.data[off..], from.stride, w, h, shift3, to, stride);
            } else {
                luma_whole_edge(from, x_int, y_int, w, h, shift3, to, stride);
            }
        }
        (xf, 0) => {
            let (rx0, ry0) = (x_int - 3, y_int);
            if is_interior(rx0, ry0, w + 7, h, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                luma_horiz_rows(&from.data[off..], from.stride, w, h, xf, shift1, to, stride);
            } else {
                luma_horiz_edge(from, rx0, ry0, w, h, xf, shift1, to, stride);
            }
        }
        (0, yf) => {
            let (rx0, ry0) = (x_int, y_int - 3);
            if is_interior(rx0, ry0, w, h + 7, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                luma_vert_rows(&from.data[off..], from.stride, w, h, yf, shift1, to, stride);
            } else {
                luma_vert_edge(from, rx0, ry0, w, h, yf, shift1, to, stride);
            }
        }
        (xf, yf) => {
            let (rx0, ry0) = (x_int - 3, y_int - 3);
            if is_interior(rx0, ry0, w + 7, h + 7, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                luma_2d_inner(&from.data[off..], from.stride, w, h, xf, yf, shift1, to, stride);
            } else {
                luma_2d_edge(from, rx0, ry0, w, h, xf, yf, shift1, to, stride);
            }
        }
    }
}

fn chroma_horiz_rows_s<S: Sample, const SHIFT: u32>(
    src: &[S],
    src_stride: usize,
    w: usize,
    rows: usize,
    x_frac: usize,
    to: &mut [i16],
    stride: usize,
) {
    let [c0, c1, c2, c3] = CHROMA_FILTER[x_frac];
    for y in 0..rows {
        let s = &src[y * src_stride..y * src_stride + w + 3];
        let (s0, s1, s2, s3) = (&s[0..w], &s[1..w + 1], &s[2..w + 2], &s[3..w + 3]);
        let d = &mut to[y * stride..y * stride + w];
        for x in 0..w {
            let sum = c0 * s0[x].get() + c1 * s1[x].get() + c2 * s2[x].get() + c3 * s3[x].get();
            d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
        }
    }
}

fn chroma_horiz_rows<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    rows: usize,
    x_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    match shift1 {
        0 => chroma_horiz_rows_s::<S, 0>(src, src_stride, w, rows, x_frac, to, stride),
        2 => chroma_horiz_rows_s::<S, 2>(src, src_stride, w, rows, x_frac, to, stride),
        4 => chroma_horiz_rows_s::<S, 4>(src, src_stride, w, rows, x_frac, to, stride),
        1 => chroma_horiz_rows_s::<S, 1>(src, src_stride, w, rows, x_frac, to, stride),
        _ => chroma_horiz_rows_s::<S, 3>(src, src_stride, w, rows, x_frac, to, stride),
    }
}

fn chroma_vert_rows_s<S: Sample, const SHIFT: u32>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    y_frac: usize,
    to: &mut [i16],
    stride: usize,
) {
    let [c0, c1, c2, c3] = CHROMA_FILTER[y_frac];
    for y in 0..h {
        let r0 = &src[y * src_stride..y * src_stride + w];
        let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + w];
        let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + w];
        let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + w];
        let d = &mut to[y * stride..y * stride + w];
        for x in 0..w {
            let sum = c0 * r0[x].get() + c1 * r1[x].get() + c2 * r2[x].get() + c3 * r3[x].get();
            d[x] = ((sum >> SHIFT) - PRED_BIAS) as i16;
        }
    }
}

fn chroma_vert_rows<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    match shift1 {
        0 => chroma_vert_rows_s::<S, 0>(src, src_stride, w, h, y_frac, to, stride),
        2 => chroma_vert_rows_s::<S, 2>(src, src_stride, w, h, y_frac, to, stride),
        4 => chroma_vert_rows_s::<S, 4>(src, src_stride, w, h, y_frac, to, stride),
        1 => chroma_vert_rows_s::<S, 1>(src, src_stride, w, h, y_frac, to, stride),
        _ => chroma_vert_rows_s::<S, 3>(src, src_stride, w, h, y_frac, to, stride),
    }
}

fn chroma_2d_inner<S: Sample>(
    src: &[S],
    src_stride: usize,
    w: usize,
    h: usize,
    x_frac: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut tmp = [0i16; 35 * 32];
    chroma_horiz_rows(src, src_stride, w, h + 3, x_frac, shift1, &mut tmp, w);
    let [c0, c1, c2, c3] = CHROMA_FILTER[y_frac];
    for y in 0..h {
        let r0 = &tmp[y * w..y * w + w];
        let r1 = &tmp[(y + 1) * w..(y + 1) * w + w];
        let r2 = &tmp[(y + 2) * w..(y + 2) * w + w];
        let r3 = &tmp[(y + 3) * w..(y + 3) * w + w];
        let d = &mut to[y * stride..y * stride + w];
        for x in 0..w {
            let sum = c0 * i32::from(r0[x])
                + c1 * i32::from(r1[x])
                + c2 * i32::from(r2[x])
                + c3 * i32::from(r3[x]);
            d[x] = (sum >> 6) as i16;
        }
    }
}

#[cold]
#[inline(never)]
fn chroma_horiz_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    x_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); CHROMA_PATCH_STRIDE * 32];
    fill_patch(from, rx0, ry0, w + 3, h, &mut patch, CHROMA_PATCH_STRIDE);
    chroma_horiz_rows(&patch, CHROMA_PATCH_STRIDE, w, h, x_frac, shift1, to, stride);
}

#[cold]
#[inline(never)]
fn chroma_vert_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); CHROMA_PATCH_STRIDE * 35];
    fill_patch(from, rx0, ry0, w, h + 3, &mut patch, CHROMA_PATCH_STRIDE);
    chroma_vert_rows(&patch, CHROMA_PATCH_STRIDE, w, h, y_frac, shift1, to, stride);
}

#[cold]
#[inline(never)]
fn chroma_2d_edge<S: Sample>(
    from: &Plane<S>,
    rx0: i64,
    ry0: i64,
    w: usize,
    h: usize,
    x_frac: usize,
    y_frac: usize,
    shift1: u32,
    to: &mut [i16],
    stride: usize,
) {
    let mut patch = [S::default(); CHROMA_PATCH_STRIDE * 35];
    fill_patch(from, rx0, ry0, w + 3, h + 3, &mut patch, CHROMA_PATCH_STRIDE);
    chroma_2d_inner(&patch, CHROMA_PATCH_STRIDE, w, h, x_frac, y_frac, shift1, to, stride);
}

/// Clauses 8.5.3.3.3.1 and 8.5.3.3.3.3: `predSamplesLX - PRED_BIAS`. `at` is in eighth samples of
/// the chroma plane, vector already added. `size`: each a multiple of 2 from 2 to 32.
pub fn chroma<S: Sample>(
    from: &Plane<S>,
    at: [i32; 2],
    size: [usize; 2],
    depth: u32,
    to: &mut [i16],
    stride: usize,
) {
    let [w, h] = size;
    if w == 0 || h == 0 || from.width == 0 || from.height == 0 {
        return;
    }
    debug_assert!(w <= 32 && h <= 32 && w % 2 == 0 && h % 2 == 0);

    let x_int = i64::from(at[0] >> 3);
    let y_int = i64::from(at[1] >> 3);
    let x_frac = (at[0] & 7) as usize;
    let y_frac = (at[1] & 7) as usize;

    let shift1 = depth.saturating_sub(8).min(4);
    let shift3 = 14u32.saturating_sub(depth).max(2);

    match (x_frac, y_frac) {
        (0, 0) => {
            if is_interior(x_int, y_int, w, h, from.width, from.height) {
                let off = y_int as usize * from.stride + x_int as usize;
                luma_whole_inner(&from.data[off..], from.stride, w, h, shift3, to, stride);
            } else {
                luma_whole_edge(from, x_int, y_int, w, h, shift3, to, stride);
            }
        }
        (xf, 0) => {
            let (rx0, ry0) = (x_int - 1, y_int);
            if is_interior(rx0, ry0, w + 3, h, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                chroma_horiz_rows(&from.data[off..], from.stride, w, h, xf, shift1, to, stride);
            } else {
                chroma_horiz_edge(from, rx0, ry0, w, h, xf, shift1, to, stride);
            }
        }
        (0, yf) => {
            let (rx0, ry0) = (x_int, y_int - 1);
            if is_interior(rx0, ry0, w, h + 3, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                chroma_vert_rows(&from.data[off..], from.stride, w, h, yf, shift1, to, stride);
            } else {
                chroma_vert_edge(from, rx0, ry0, w, h, yf, shift1, to, stride);
            }
        }
        (xf, yf) => {
            let (rx0, ry0) = (x_int - 1, y_int - 1);
            if is_interior(rx0, ry0, w + 3, h + 3, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                chroma_2d_inner(&from.data[off..], from.stride, w, h, xf, yf, shift1, to, stride);
            } else {
                chroma_2d_edge(from, rx0, ry0, w, h, xf, yf, shift1, to, stride);
            }
        }
    }
}

/// Clause 8.5.3.3.4.2 with one prediction (8-262).
/// `from` holds values biased by `-PRED_BIAS` (as returned by [`luma`] and [`chroma`]); this
/// function adds `PRED_BIAS` back before shifting and clipping.
pub fn plain_one<S: Sample>(
    from: &[i16],
    from_stride: usize,
    size: [usize; 2],
    depth: u32,
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let shift1 = 14u32.saturating_sub(depth).max(2);

    match shift1 {
        6 => {
            const BIAS: i32 = PRED_BIAS + 32;
            for y in 0..h {
                let src = &from[y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(src[x]) + BIAS) >> 6).clamp(0, max_val));
                }
            }
        }
        4 => {
            const BIAS: i32 = PRED_BIAS + 8;
            for y in 0..h {
                let src = &from[y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(src[x]) + BIAS) >> 4).clamp(0, max_val));
                }
            }
        }
        sh => {
            let bias = PRED_BIAS + (1i32 << (sh - 1));
            for y in 0..h {
                let src = &from[y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(src[x]) + bias) >> sh).clamp(0, max_val));
                }
            }
        }
    }
}

/// Clause 8.5.3.3.4.2 with two predictions (8-264). Both have the same stride.
/// `from[0]` and `from[1]` hold values biased by `-PRED_BIAS` (as returned by [`luma`] and
/// [`chroma`]); this function adds `PRED_BIAS` back to each before shifting and clipping.
pub fn plain_two<S: Sample>(
    from: [&[i16]; 2],
    from_stride: usize,
    size: [usize; 2],
    depth: u32,
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let shift2 = 15u32.saturating_sub(depth).max(3);

    match shift2 {
        7 => {
            const BIAS: i32 = 2 * PRED_BIAS + 64;
            for y in 0..h {
                let s0 = &from[0][y * from_stride..y * from_stride + w];
                let s1 = &from[1][y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(s0[x]) + i32::from(s1[x]) + BIAS) >> 7).clamp(0, max_val));
                }
            }
        }
        5 => {
            const BIAS: i32 = 2 * PRED_BIAS + 16;
            for y in 0..h {
                let s0 = &from[0][y * from_stride..y * from_stride + w];
                let s1 = &from[1][y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(s0[x]) + i32::from(s1[x]) + BIAS) >> 5).clamp(0, max_val));
                }
            }
        }
        sh => {
            let bias = 2 * PRED_BIAS + (1i32 << (sh - 1));
            for y in 0..h {
                let s0 = &from[0][y * from_stride..y * from_stride + w];
                let s1 = &from[1][y * from_stride..y * from_stride + w];
                let dst = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst[x] = S::put(((i32::from(s0[x]) + i32::from(s1[x]) + bias) >> sh).clamp(0, max_val));
                }
            }
        }
    }
}

/// Clause 8.5.3.3.4.3 with one prediction (8-275). `denominator` is luma_log2_weight_denom or
/// ChromaLog2WeightDenom, 0..=7, WITHOUT shift1: adding shift1 (8-265, 8-270) belongs in here.
/// `from` holds values biased by `-PRED_BIAS` (as returned by [`luma`] and [`chroma`]); this
/// function adds `PRED_BIAS` back before weighting.
pub fn weighted_one<S: Sample>(
    from: &[i16],
    from_stride: usize,
    size: [usize; 2],
    depth: u32,
    denominator: u32,
    by: Weight,
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let shift1 = 14u32.saturating_sub(depth).max(2);
    let bd_shift = depth.saturating_sub(8).min(8);

    if (-1024..=1024).contains(&by.weight)
        && (-1024..=1024).contains(&by.offset)
        && denominator <= 7
    {
        let log2_wd = denominator + shift1;
        let o0 = by.offset << bd_shift;
        let w0 = by.weight;
        let bias = PRED_BIAS * w0 + (1i32 << (log2_wd - 1)) + (o0 << log2_wd);
        for y in 0..h {
            let src = &from[y * from_stride..y * from_stride + w];
            let dst = &mut to[y * stride..y * stride + w];
            for x in 0..w {
                let v = ((i32::from(src[x]) * w0 + bias) >> log2_wd).clamp(0, max_val);
                dst[x] = S::put(v);
            }
        }
    } else {
        let log2_wd = u64::from(denominator) + u64::from(shift1);
        let o0 = i128::from(by.offset) << bd_shift;
        let w0 = i128::from(by.weight);
        let max128 = i128::from(max_val);
        for y in 0..h {
            let src = &from[y * from_stride..y * from_stride + w];
            let dst = &mut to[y * stride..y * stride + w];
            for x in 0..w {
                let prod = (i128::from(src[x]) + i128::from(PRED_BIAS)) * w0;
                let weighted = if log2_wd >= 64 {
                    0
                } else {
                    (prod + (1i128 << (log2_wd - 1))) >> log2_wd
                };
                let v = (weighted + o0).clamp(0, max128) as i32;
                dst[x] = S::put(v);
            }
        }
    }
}

/// Clause 8.5.3.3.4.3 with two predictions (8-277), list 0 first.
/// `from[0]` and `from[1]` hold values biased by `-PRED_BIAS` (as returned by [`luma`] and
/// [`chroma`]); this function adds `PRED_BIAS` back to each before weighting.
pub fn weighted_two<S: Sample>(
    from: [&[i16]; 2],
    from_stride: usize,
    size: [usize; 2],
    depth: u32,
    denominator: u32,
    by: [Weight; 2],
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let shift1 = 14u32.saturating_sub(depth).max(2);
    let bd_shift = depth.saturating_sub(8).min(8);

    if (-1024..=1024).contains(&by[0].weight)
        && (-1024..=1024).contains(&by[1].weight)
        && (-1024..=1024).contains(&by[0].offset)
        && (-1024..=1024).contains(&by[1].offset)
        && denominator <= 7
    {
        let log2_wd = denominator + shift1;
        let o0 = by[0].offset << bd_shift;
        let o1 = by[1].offset << bd_shift;
        let w0 = by[0].weight;
        let w1 = by[1].weight;
        let bias = PRED_BIAS * (w0 + w1) + ((o0 + o1 + 1) << log2_wd);
        let shift = log2_wd + 1;
        for y in 0..h {
            let s0 = &from[0][y * from_stride..y * from_stride + w];
            let s1 = &from[1][y * from_stride..y * from_stride + w];
            let dst = &mut to[y * stride..y * stride + w];
            for x in 0..w {
                let v = ((i32::from(s0[x]) * w0 + i32::from(s1[x]) * w1 + bias) >> shift)
                    .clamp(0, max_val);
                dst[x] = S::put(v);
            }
        }
    } else {
        let log2_wd = u64::from(denominator) + u64::from(shift1);
        let o0 = i128::from(by[0].offset) << bd_shift;
        let o1 = i128::from(by[1].offset) << bd_shift;
        let o_sum = o0 + o1 + 1;
        let w0 = i128::from(by[0].weight);
        let w1 = i128::from(by[1].weight);
        let max128 = i128::from(max_val);
        for y in 0..h {
            let s0 = &from[0][y * from_stride..y * from_stride + w];
            let s1 = &from[1][y * from_stride..y * from_stride + w];
            let dst = &mut to[y * stride..y * stride + w];
            for x in 0..w {
                let prod = (i128::from(s0[x]) + i128::from(PRED_BIAS)) * w0
                    + (i128::from(s1[x]) + i128::from(PRED_BIAS)) * w1;
                let raw = if log2_wd >= 64 {
                    if (o_sum & 1) == 0 {
                        (o_sum >> 1) + i128::from(prod < 0) * -1
                    } else {
                        o_sum >> 1
                    }
                } else {
                    (prod + (o_sum << log2_wd)) >> (log2_wd + 1)
                };
                let v = raw.clamp(0, max128) as i32;
                dst[x] = S::put(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    /// Deterministic SplitMix64 PRNG so every test failure repeats identically.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn range_usize(&mut self, lo: usize, hi_incl: usize) -> usize {
            lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
        }

        fn range_i32(&mut self, lo: i32, hi_incl: i32) -> i32 {
            let span = (i64::from(hi_incl) - i64::from(lo) + 1) as u64;
            (i64::from(lo) + (self.next_u64() % span) as i64) as i32
        }
    }

    // -------------------------------------------------------------------------
    // Separate literal transcription of ITU-T Rec. H.265 (V11, 01/2026) formulas
    // -------------------------------------------------------------------------

    fn ref_clip3_i64(x: i64, y: i64, z: i64) -> i64 {
        if z < x {
            x
        } else if z > y {
            y
        } else {
            z
        }
    }

    /// Literal Equations (8-222)/(8-223) and (8-239)/(8-240): single clipped sample lookup.
    fn ref_plane_get<S: Sample>(plane: &Plane<S>, x: i64, y: i64) -> i32 {
        let cx = ref_clip3_i64(0, plane.width as i64 - 1, x) as usize;
        let cy = ref_clip3_i64(0, plane.height as i64 - 1, y) as usize;
        assert!(cx < plane.width && cy < plane.height);
        plane.data[cy * plane.stride + cx].get()
    }

    /// Literal Clause 8.5.3.3.3.2 (Equations 8-222..8-238, Table 8-8) for one luma sample.
    fn ref_luma_sample<S: Sample>(
        from: &Plane<S>,
        x_int: i64,
        y_int: i64,
        x_frac: i32,
        y_frac: i32,
        depth: u32,
    ) -> i32 {
        let shift1 = std::cmp::min(4, depth - 8);
        let shift2 = 6u32;
        let shift3 = std::cmp::max(2, 14 - depth);

        let a = |i: i64, j: i64| ref_plane_get(from, x_int + i, y_int + j);

        // Horizontal 1D intermediates a_{0,j}, b_{0,j}, c_{0,j} (Eqs. 8-224..8-226)
        let a_0 = |j: i64| {
            (-a(-3, j) + 4 * a(-2, j) - 10 * a(-1, j) + 58 * a(0, j) + 17 * a(1, j)
                - 5 * a(2, j)
                + a(3, j))
                >> shift1
        };
        let b_0 = |j: i64| {
            (-a(-3, j) + 4 * a(-2, j) - 11 * a(-1, j) + 40 * a(0, j) + 40 * a(1, j)
                - 11 * a(2, j)
                + 4 * a(3, j)
                - a(4, j))
                >> shift1
        };
        let c_0 = |j: i64| {
            (a(-2, j) - 5 * a(-1, j) + 17 * a(0, j) + 58 * a(1, j) - 10 * a(2, j) + 4 * a(3, j)
                - a(4, j))
                >> shift1
        };

        // Table 8-8
        match (x_frac, y_frac) {
            (0, 0) => a(0, 0) << shift3,
            (1, 0) => a_0(0),
            (2, 0) => b_0(0),
            (3, 0) => c_0(0),
            (0, 1) => {
                // Eq. (8-227) d_{0,0}
                (-a(0, -3) + 4 * a(0, -2) - 10 * a(0, -1) + 58 * a(0, 0) + 17 * a(0, 1)
                    - 5 * a(0, 2)
                    + a(0, 3))
                    >> shift1
            }
            (0, 2) => {
                // Eq. (8-228) h_{0,0}
                (-a(0, -3) + 4 * a(0, -2) - 11 * a(0, -1) + 40 * a(0, 0) + 40 * a(0, 1)
                    - 11 * a(0, 2)
                    + 4 * a(0, 3)
                    - a(0, 4))
                    >> shift1
            }
            (0, 3) => {
                // Eq. (8-229) n_{0,0}
                (a(0, -2) - 5 * a(0, -1) + 17 * a(0, 0) + 58 * a(0, 1) - 10 * a(0, 2)
                    + 4 * a(0, 3)
                    - a(0, 4))
                    >> shift1
            }
            (1, 1) => {
                // Eq. (8-230) e_{0,0}
                (-a_0(-3) + 4 * a_0(-2) - 10 * a_0(-1) + 58 * a_0(0) + 17 * a_0(1) - 5 * a_0(2)
                    + a_0(3))
                    >> shift2
            }
            (1, 2) => {
                // Eq. (8-231) i_{0,0}
                (-a_0(-3) + 4 * a_0(-2) - 11 * a_0(-1) + 40 * a_0(0) + 40 * a_0(1) - 11 * a_0(2)
                    + 4 * a_0(3)
                    - a_0(4))
                    >> shift2
            }
            (1, 3) => {
                // Eq. (8-232) p_{0,0}
                (a_0(-2) - 5 * a_0(-1) + 17 * a_0(0) + 58 * a_0(1) - 10 * a_0(2) + 4 * a_0(3)
                    - a_0(4))
                    >> shift2
            }
            (2, 1) => {
                // Eq. (8-233) f_{0,0}
                (-b_0(-3) + 4 * b_0(-2) - 10 * b_0(-1) + 58 * b_0(0) + 17 * b_0(1) - 5 * b_0(2)
                    + b_0(3))
                    >> shift2
            }
            (2, 2) => {
                // Eq. (8-234) j_{0,0}
                (-b_0(-3) + 4 * b_0(-2) - 11 * b_0(-1) + 40 * b_0(0) + 40 * b_0(1) - 11 * b_0(2)
                    + 4 * b_0(3)
                    - b_0(4))
                    >> shift2
            }
            (2, 3) => {
                // Eq. (8-235) q_{0,0}
                (b_0(-2) - 5 * b_0(-1) + 17 * b_0(0) + 58 * b_0(1) - 10 * b_0(2) + 4 * b_0(3)
                    - b_0(4))
                    >> shift2
            }
            (3, 1) => {
                // Eq. (8-236) g_{0,0}
                (-c_0(-3) + 4 * c_0(-2) - 10 * c_0(-1) + 58 * c_0(0) + 17 * c_0(1) - 5 * c_0(2)
                    + c_0(3))
                    >> shift2
            }
            (3, 2) => {
                // Eq. (8-237) k_{0,0}
                (-c_0(-3) + 4 * c_0(-2) - 11 * c_0(-1) + 40 * c_0(0) + 40 * c_0(1) - 11 * c_0(2)
                    + 4 * c_0(3)
                    - c_0(4))
                    >> shift2
            }
            (3, 3) => {
                // Eq. (8-238) r_{0,0}
                (c_0(-2) - 5 * c_0(-1) + 17 * c_0(0) + 58 * c_0(1) - 10 * c_0(2) + 4 * c_0(3)
                    - c_0(4))
                    >> shift2
            }
            _ => unreachable!(),
        }
    }

    /// Literal Clause 8.5.3.3.3.3 (Equations 8-239..8-261, Table 8-9) for one chroma sample.
    fn ref_chroma_sample<S: Sample>(
        from: &Plane<S>,
        x_int: i64,
        y_int: i64,
        x_frac: i32,
        y_frac: i32,
        depth: u32,
    ) -> i32 {
        let shift1 = std::cmp::min(4, depth - 8);
        let shift2 = 6u32;
        let shift3 = std::cmp::max(2, 14 - depth);

        let b = |i: i64, j: i64| ref_plane_get(from, x_int + i, y_int + j);

        // Eqs. (8-241..8-247)
        let ax = |xf: i32, j: i64| -> i32 {
            let sum = match xf {
                1 => -2 * b(-1, j) + 58 * b(0, j) + 10 * b(1, j) - 2 * b(2, j),
                2 => -4 * b(-1, j) + 54 * b(0, j) + 16 * b(1, j) - 2 * b(2, j),
                3 => -6 * b(-1, j) + 46 * b(0, j) + 28 * b(1, j) - 4 * b(2, j),
                4 => -4 * b(-1, j) + 36 * b(0, j) + 36 * b(1, j) - 4 * b(2, j),
                5 => -4 * b(-1, j) + 28 * b(0, j) + 46 * b(1, j) - 6 * b(2, j),
                6 => -2 * b(-1, j) + 16 * b(0, j) + 54 * b(1, j) - 4 * b(2, j),
                7 => -2 * b(-1, j) + 10 * b(0, j) + 58 * b(1, j) - 2 * b(2, j),
                _ => unreachable!(),
            };
            sum >> shift1
        };

        let vert_sum = |yf: i32, v0: i32, v1: i32, v2: i32, v3: i32| -> i32 {
            match yf {
                1 => -2 * v0 + 58 * v1 + 10 * v2 - 2 * v3,
                2 => -4 * v0 + 54 * v1 + 16 * v2 - 2 * v3,
                3 => -6 * v0 + 46 * v1 + 28 * v2 - 4 * v3,
                4 => -4 * v0 + 36 * v1 + 36 * v2 - 4 * v3,
                5 => -4 * v0 + 28 * v1 + 46 * v2 - 6 * v3,
                6 => -2 * v0 + 16 * v1 + 54 * v2 - 4 * v3,
                7 => -2 * v0 + 10 * v1 + 58 * v2 - 2 * v3,
                _ => unreachable!(),
            }
        };

        match (x_frac, y_frac) {
            (0, 0) => b(0, 0) << shift3,
            (xf, 0) => ax(xf, 0),
            (0, yf) => vert_sum(yf, b(0, -1), b(0, 0), b(0, 1), b(0, 2)) >> shift1,
            (xf, yf) => vert_sum(yf, ax(xf, -1), ax(xf, 0), ax(xf, 1), ax(xf, 2)) >> shift2,
        }
    }

    /// Literal Clause 8.5.3.3.4.2 Eq. (8-262) on unbiased wide-integer `predSamplesLX`.
    fn ref_plain_one_unbiased(p: i64, depth: u32) -> i32 {
        let shift1 = std::cmp::max(2, 14 - depth);
        let offset1 = 1i64 << (shift1 - 1);
        ref_clip3_i64(0, (1i64 << depth) - 1, (p + offset1) >> shift1) as i32
    }

    /// Literal Clause 8.5.3.3.4.2 Eq. (8-264) on unbiased wide-integer `predSamplesLX`.
    fn ref_plain_two_unbiased(p0: i64, p1: i64, depth: u32) -> i32 {
        let shift2 = std::cmp::max(3, 15 - depth);
        let offset2 = 1i64 << (shift2 - 1);
        ref_clip3_i64(0, (1i64 << depth) - 1, (p0 + p1 + offset2) >> shift2) as i32
    }

    /// Literal Clause 8.5.3.3.4.3 Eqs. (8-265), (8-268), (8-275) on unbiased wide-integer input.
    fn ref_weighted_one_unbiased(p: i64, depth: u32, denom: u32, by: Weight) -> i32 {
        let shift1 = std::cmp::max(2, 14 - depth);
        let log2_wd = denom + shift1;
        let o0 = i64::from(by.offset) << (depth - 8);
        ref_clip3_i64(
            0,
            (1i64 << depth) - 1,
            ((p * i64::from(by.weight) + (1i64 << (log2_wd - 1))) >> log2_wd) + o0,
        ) as i32
    }

    /// Literal Clause 8.5.3.3.4.3 Eqs. (8-265), (8-268), (8-269), (8-277) on unbiased wide-integer inputs.
    fn ref_weighted_two_unbiased(
        p0: i64,
        p1: i64,
        depth: u32,
        denom: u32,
        by: [Weight; 2],
    ) -> i32 {
        let shift1 = std::cmp::max(2, 14 - depth);
        let log2_wd = denom + shift1;
        let o0 = i64::from(by[0].offset) << (depth - 8);
        let o1 = i64::from(by[1].offset) << (depth - 8);
        ref_clip3_i64(
            0,
            (1i64 << depth) - 1,
            (p0 * i64::from(by[0].weight)
                + p1 * i64::from(by[1].weight)
                + ((o0 + o1 + 1) << log2_wd))
                >> (log2_wd + 1),
        ) as i32
    }

    fn ref_plain_one_sample(p: i16, depth: u32) -> i32 {
        ref_plain_one_unbiased(i64::from(p) + i64::from(PRED_BIAS), depth)
    }

    fn ref_plain_two_sample(p0: i16, p1: i16, depth: u32) -> i32 {
        ref_plain_two_unbiased(
            i64::from(p0) + i64::from(PRED_BIAS),
            i64::from(p1) + i64::from(PRED_BIAS),
            depth,
        )
    }

    fn ref_weighted_one_sample(p: i16, depth: u32, denom: u32, by: Weight) -> i32 {
        ref_weighted_one_unbiased(i64::from(p) + i64::from(PRED_BIAS), depth, denom, by)
    }

    fn ref_weighted_two_sample(p0: i16, p1: i16, depth: u32, denom: u32, by: [Weight; 2]) -> i32 {
        ref_weighted_two_unbiased(
            i64::from(p0) + i64::from(PRED_BIAS),
            i64::from(p1) + i64::from(PRED_BIAS),
            depth,
            denom,
            by,
        )
    }

    fn make_plane<S: Sample>(
        rng: &mut Rng,
        width: usize,
        height: usize,
        extra_stride: usize,
        max_val: i32,
        poison: S,
    ) -> (Vec<S>, usize) {
        let stride = width + extra_stride;
        let mut data = vec![poison; stride * height + extra_stride];
        for y in 0..height {
            for x in 0..width {
                let roll = rng.next_u64() & 15;
                let v = match roll {
                    0 => 0,
                    1 => max_val,
                    _ => rng.range_i32(0, max_val),
                };
                data[y * stride + x] = S::put(v);
            }
        }
        (data, stride)
    }

    fn make_guarded_i16(
        rng: &mut Rng,
        h: usize,
        stride: usize,
        prefix: usize,
        suffix: usize,
    ) -> (Vec<i16>, Vec<i16>) {
        let total = prefix + stride * h + suffix;
        let mut buf = vec![0i16; total];
        for slot in &mut buf {
            *slot = rng.range_i32(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
        let orig = buf.clone();
        (buf, orig)
    }

    fn make_guarded_sample<S: Sample>(
        rng: &mut Rng,
        h: usize,
        stride: usize,
        prefix: usize,
        suffix: usize,
        max_val: i32,
    ) -> (Vec<S>, Vec<S>) {
        let total = prefix + stride * h + suffix;
        let mut buf = vec![S::default(); total];
        for slot in &mut buf {
            *slot = S::put(rng.range_i32(0, max_val));
        }
        let orig = buf.clone();
        (buf, orig)
    }

    fn assert_guards_untouched<T: PartialEq + std::fmt::Debug>(
        buf: &[T],
        orig: &[T],
        prefix: usize,
        stride: usize,
        w: usize,
        h: usize,
    ) {
        assert_eq!(&buf[..prefix], &orig[..prefix], "prefix guard modified");
        for y in 0..h {
            let row_start = prefix + y * stride;
            assert_eq!(
                &buf[row_start + w..row_start + stride],
                &orig[row_start + w..row_start + stride],
                "row {y} stride padding modified"
            );
        }
        let end = prefix + h * stride;
        assert_eq!(&buf[end..], &orig[end..], "suffix guard modified");
    }

    fn verify_luma_for_depth<S: Sample>(depth: u32, seed: u64, poison: S) -> usize {
        let mut rng = Rng::new(seed);
        let max_val = (1i32 << depth) - 1;
        // Include non-multiple-of-16 dimensions (multiple of 8) AND minimum 8x8 plane.
        let (data_main, stride_main) = make_plane(&mut rng, 88, 72, 13, max_val, poison);
        let plane_main = Plane {
            data: &data_main,
            stride: stride_main,
            width: 88,
            height: 72,
        };
        let (data_min, stride_min) = make_plane(&mut rng, 8, 8, 7, max_val, poison);
        let plane_min = Plane {
            data: &data_min,
            stride: stride_min,
            width: 8,
            height: 8,
        };

        // Cover every HEVC PU size including AMP (12, 24, 48 wide or high) and 4..=64.
        let sizes: &[[usize; 2]] = &[
            [4, 4],
            [4, 8],
            [8, 4],
            [8, 8],
            [4, 16],
            [16, 4],
            [8, 16],
            [16, 8],
            [12, 16],
            [16, 12],
            [16, 16],
            [8, 32],
            [32, 8],
            [16, 32],
            [32, 16],
            [24, 32],
            [32, 24],
            [32, 32],
            [16, 64],
            [64, 16],
            [32, 64],
            [64, 32],
            [48, 64],
            [64, 48],
            [64, 64],
        ];

        let edge_coords: &[(i32, i32)] = &[
            (0, 0),            // top-left corner
            (88 - 16, 0),      // top-right edge
            (0, 72 - 16),      // bottom-left edge
            (88 - 4, 72 - 4),  // bottom-right corner
            (-3, -3),          // top-left partially outside
            (85, -2),          // top-right partially outside
            (-4, 69),          // bottom-left partially outside
            (84, 68),          // bottom-right partially outside
            (20, -15),         // outside top
            (20, 80),          // outside bottom
            (-15, 10),         // outside left
            (95, 10),          // outside right
            (-262_144, 10),    // far outside left (-2^20 qpel)
            (262_140, 10),     // far outside right (+2^20 qpel)
            (10, -262_144),    // far outside top
            (10, 262_140),     // far outside bottom
        ];

        let mut cases = 0usize;
        for (si, &size) in sizes.iter().enumerate() {
            let [w, h] = size;
            for y_frac in 0..4 {
                for x_frac in 0..4 {
                    let frac_idx = (y_frac * 4 + x_frac) as usize;
                    // Strictly interior coordinate when block fits with 8-tap halo (w+7<=88, h+7<=72).
                    let interior = if w + 7 <= plane_main.width && h + 7 <= plane_main.height {
                        (
                            rng.range_i32(3, (plane_main.width - w - 4) as i32),
                            rng.range_i32(3, (plane_main.height - h - 4) as i32),
                        )
                    } else {
                        (4, 4)
                    };
                    let coords = [
                        interior,
                        edge_coords[(si + frac_idx) % edge_coords.len()],
                        (
                            rng.range_i32(-20, plane_main.width as i32 + 20),
                            rng.range_i32(-20, plane_main.height as i32 + 20),
                        ),
                    ];
                    for (ix, iy) in coords {
                        let at = [ix * 4 + x_frac, iy * 4 + y_frac];
                        let dst_stride = w + rng.range_usize(0, 11);
                        let prefix = rng.range_usize(1, 7);
                        let suffix = rng.range_usize(1, 7);
                        let (mut buf, orig) =
                            make_guarded_i16(&mut rng, h, dst_stride, prefix, suffix);

                        luma(&plane_main, at, size, depth, &mut buf[prefix..], dst_stride);
                        assert_guards_untouched(&buf, &orig, prefix, dst_stride, w, h);

                        let x_int = i64::from(at[0] >> 2);
                        let y_int = i64::from(at[1] >> 2);
                        let xf = at[0] & 3;
                        let yf = at[1] & 3;
                        for y in 0..h {
                            for x in 0..w {
                                let want = ref_luma_sample(
                                    &plane_main,
                                    x_int + x as i64,
                                    y_int + y as i64,
                                    xf,
                                    yf,
                                    depth,
                                ) - PRED_BIAS;
                                assert!(
                                    (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&want),
                                    "biased sample outside i16"
                                );
                                let got = i32::from(buf[prefix + y * dst_stride + x]);
                                assert_eq!(
                                    got, want,
                                    "luma mismatch depth={depth} size={size:?} at={at:?} ({x},{y})"
                                );
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }

        // Minimum 8x8 luma plane tested with all 16 positions for 4x4, 12x16, and 64x64 blocks.
        for &size in &[[4, 4], [12, 16], [64, 64]] {
            let [w, h] = size;
            for y_frac in 0..4 {
                for x_frac in 0..4 {
                    let at = [(-2) * 4 + x_frac, (-1) * 4 + y_frac];
                    let dst_stride = w + 5;
                    let (mut buf, orig) = make_guarded_i16(&mut rng, h, dst_stride, 3, 3);
                    luma(&plane_min, at, size, depth, &mut buf[3..], dst_stride);
                    assert_guards_untouched(&buf, &orig, 3, dst_stride, w, h);

                    let x_int = i64::from(at[0] >> 2);
                    let y_int = i64::from(at[1] >> 2);
                    for y in 0..h {
                        for x in 0..w {
                            let want = ref_luma_sample(
                                &plane_min,
                                x_int + x as i64,
                                y_int + y as i64,
                                at[0] & 3,
                                at[1] & 3,
                                depth,
                            ) - PRED_BIAS;
                            let got = i32::from(buf[3 + y * dst_stride + x]);
                            assert_eq!(got, want, "min-plane luma mismatch depth={depth} {size:?}");
                        }
                    }
                    cases += 1;
                }
            }
        }

        cases
    }

    fn verify_chroma_for_depth<S: Sample>(depth: u32, seed: u64, poison: S) -> usize {
        let mut rng = Rng::new(seed);
        let max_val = (1i32 << depth) - 1;
        let (data_main, stride_main) = make_plane(&mut rng, 44, 36, 9, max_val, poison);
        let plane_main = Plane {
            data: &data_main,
            stride: stride_main,
            width: 44,
            height: 36,
        };
        let (data_min, stride_min) = make_plane(&mut rng, 4, 4, 5, max_val, poison);
        let plane_min = Plane {
            data: &data_min,
            stride: stride_min,
            width: 4,
            height: 4,
        };

        let sizes: &[[usize; 2]] = &[
            [2, 2],
            [2, 4],
            [4, 2],
            [4, 4],
            [2, 8],
            [8, 2],
            [4, 8],
            [8, 4],
            [6, 8],
            [8, 6],
            [8, 8],
            [4, 16],
            [16, 4],
            [8, 16],
            [16, 8],
            [12, 16],
            [16, 12],
            [16, 16],
            [8, 32],
            [32, 8],
            [16, 32],
            [32, 16],
            [24, 32],
            [32, 24],
            [32, 32],
        ];

        let edge_coords: &[(i32, i32)] = &[
            (0, 0),
            (43, 0),
            (0, 35),
            (43, 35),
            (-1, -1),
            (41, -2),
            (-2, 33),
            (40, 32),
            (-131_072, 4),
            (131_070, 4),
            (4, -131_072),
            (4, 131_070),
        ];

        let mut cases = 0usize;
        for (si, &size) in sizes.iter().enumerate() {
            let [w, h] = size;
            for y_frac in 0..8 {
                for x_frac in 0..8 {
                    let frac_idx = (y_frac * 8 + x_frac) as usize;
                    let interior = if w + 3 <= plane_main.width && h + 3 <= plane_main.height {
                        (
                            rng.range_i32(1, (plane_main.width - w - 2) as i32),
                            rng.range_i32(1, (plane_main.height - h - 2) as i32),
                        )
                    } else {
                        (1, 1)
                    };
                    let coords = [
                        interior,
                        edge_coords[(si + frac_idx) % edge_coords.len()],
                    ];
                    for (ix, iy) in coords {
                        let at = [ix * 8 + x_frac, iy * 8 + y_frac];
                        let dst_stride = w + rng.range_usize(0, 7);
                        let prefix = rng.range_usize(1, 5);
                        let suffix = rng.range_usize(1, 5);
                        let (mut buf, orig) =
                            make_guarded_i16(&mut rng, h, dst_stride, prefix, suffix);

                        chroma(&plane_main, at, size, depth, &mut buf[prefix..], dst_stride);
                        assert_guards_untouched(&buf, &orig, prefix, dst_stride, w, h);

                        let x_int = i64::from(at[0] >> 3);
                        let y_int = i64::from(at[1] >> 3);
                        let xf = at[0] & 7;
                        let yf = at[1] & 7;
                        for y in 0..h {
                            for x in 0..w {
                                let want = ref_chroma_sample(
                                    &plane_main,
                                    x_int + x as i64,
                                    y_int + y as i64,
                                    xf,
                                    yf,
                                    depth,
                                ) - PRED_BIAS;
                                let got = i32::from(buf[prefix + y * dst_stride + x]);
                                assert_eq!(
                                    got, want,
                                    "chroma mismatch depth={depth} size={size:?} at={at:?} ({x},{y})"
                                );
                            }
                        }
                        cases += 1;
                    }
                }
            }
        }

        // Minimum 4x4 chroma plane with all 64 positions on 6x8 and 32x32 blocks.
        for &size in &[[6, 8], [32, 32]] {
            let [w, h] = size;
            for y_frac in 0..8 {
                for x_frac in 0..8 {
                    let at = [(-1) * 8 + x_frac, (-1) * 8 + y_frac];
                    let dst_stride = w + 3;
                    let (mut buf, orig) = make_guarded_i16(&mut rng, h, dst_stride, 2, 2);
                    chroma(&plane_min, at, size, depth, &mut buf[2..], dst_stride);
                    assert_guards_untouched(&buf, &orig, 2, dst_stride, w, h);
                    let x_int = i64::from(at[0] >> 3);
                    let y_int = i64::from(at[1] >> 3);
                    for y in 0..h {
                        for x in 0..w {
                            let want = ref_chroma_sample(
                                &plane_min,
                                x_int + x as i64,
                                y_int + y as i64,
                                at[0] & 7,
                                at[1] & 7,
                                depth,
                            ) - PRED_BIAS;
                            let got = i32::from(buf[2 + y * dst_stride + x]);
                            assert_eq!(got, want, "min-plane chroma mismatch depth={depth} {size:?}");
                        }
                    }
                    cases += 1;
                }
            }
        }

        cases
    }

    #[test]
    fn luma_all_16_positions_8bit_and_10bit() {
        let c8 = verify_luma_for_depth::<u8>(8, 0x2650_0001_1111_2222, 0xA5u8);
        let c10 = verify_luma_for_depth::<u16>(10, 0x2650_0002_3333_4444, 0x03FFu16);
        assert_eq!(c8, 25 * 16 * 3 + 3 * 16);
        assert_eq!(c10, 25 * 16 * 3 + 3 * 16);
    }

    #[test]
    fn chroma_all_64_positions_8bit_and_10bit() {
        let c8 = verify_chroma_for_depth::<u8>(8, 0x2650_0003_5555_6666, 0x5Au8);
        let c10 = verify_chroma_for_depth::<u16>(10, 0x2650_0004_7777_8888, 0x03FEu16);
        assert_eq!(c8, 25 * 64 * 2 + 2 * 64);
        assert_eq!(c10, 25 * 64 * 2 + 2 * 64);
    }

    #[test]
    fn plain_one_and_two_against_formulas() {
        fn run<S: Sample + PartialEq + std::fmt::Debug>(depth: u32, seed: u64) {
            let mut rng = Rng::new(seed);
            let max_val = (1i32 << depth) - 1;
            let sizes: &[[usize; 2]] = &[
                [2, 2],
                [4, 4],
                [6, 8],
                [12, 16],
                [16, 16],
                [24, 32],
                [32, 32],
                [48, 64],
                [64, 64],
            ];
            let special = [i16::MIN, -16384, -33, -1, 0, 1, 32, 16384, i16::MAX];

            for &[w, h] in sizes {
                let from_stride = w + rng.range_usize(0, 11);
                let to_stride = w + rng.range_usize(0, 11);
                let prefix = 5;
                let suffix = 5;

                let (mut src0, _) = make_guarded_i16(&mut rng, h, from_stride, 0, 4);
                let (mut src1, _) = make_guarded_i16(&mut rng, h, from_stride, 0, 4);
                // Inject extreme i16 values into row 0.
                for (i, &val) in special.iter().enumerate() {
                    if i < w {
                        src0[i] = val;
                        src1[i] = special[(i + 3) % special.len()];
                    }
                }
                if h >= 2 && w >= 2 {
                    src0[from_stride] = i16::MIN;
                    src1[from_stride] = i16::MIN;
                    src0[from_stride + 1] = i16::MAX;
                    src1[from_stride + 1] = i16::MAX;
                }

                // plain_one
                let (mut dst, orig) =
                    make_guarded_sample::<S>(&mut rng, h, to_stride, prefix, suffix, max_val);
                plain_one(&src0, from_stride, [w, h], depth, &mut dst[prefix..], to_stride);
                assert_guards_untouched(&dst, &orig, prefix, to_stride, w, h);
                for y in 0..h {
                    for x in 0..w {
                        let want = ref_plain_one_sample(src0[y * from_stride + x], depth);
                        let got = dst[prefix + y * to_stride + x].get();
                        assert_eq!(got, want, "plain_one mismatch depth={depth} {w}x{h} ({x},{y})");
                    }
                }

                // plain_two
                let (mut dst2, orig2) =
                    make_guarded_sample::<S>(&mut rng, h, to_stride, prefix, suffix, max_val);
                plain_two(
                    [&src0, &src1],
                    from_stride,
                    [w, h],
                    depth,
                    &mut dst2[prefix..],
                    to_stride,
                );
                assert_guards_untouched(&dst2, &orig2, prefix, to_stride, w, h);
                for y in 0..h {
                    for x in 0..w {
                        let want = ref_plain_two_sample(
                            src0[y * from_stride + x],
                            src1[y * from_stride + x],
                            depth,
                        );
                        let got = dst2[prefix + y * to_stride + x].get();
                        assert_eq!(got, want, "plain_two mismatch depth={depth} {w}x{h} ({x},{y})");
                    }
                }
            }
        }
        run::<u8>(8, 0x2650_0005_AAAA_BBBB);
        run::<u16>(10, 0x2650_0006_CCCC_DDDD);
    }

    #[test]
    fn weighted_one_and_two_against_formulas() {
        fn run<S: Sample + PartialEq + std::fmt::Debug>(depth: u32, seed: u64) {
            let mut rng = Rng::new(seed);
            let max_val = (1i32 << depth) - 1;
            let sizes: &[[usize; 2]] = &[
                [2, 2],
                [4, 4],
                [6, 8],
                [12, 16],
                [16, 16],
                [24, 32],
                [48, 16],
                [64, 8],
            ];
            let edge_weights = [-127i32, -126, -64, -1, 0, 1, 64, 128, 254, 255];
            let edge_offsets = [-128i32, -127, -1, 0, 1, 127];

            // weighted_one across all denominators 0..=7, edge weights & offsets, extreme i16s
            for denom in 0..=7u32 {
                for &w0 in &edge_weights {
                    for &o0 in &edge_offsets {
                        let [w, h] = sizes[rng.range_usize(0, sizes.len() - 1)];
                        let from_stride = w + rng.range_usize(0, 7);
                        let to_stride = w + rng.range_usize(0, 7);
                        let prefix = 4;
                        let suffix = 4;
                        let (mut src, _) = make_guarded_i16(&mut rng, h, from_stride, 0, 2);
                        src[0] = i16::MIN;
                        src[1] = i16::MAX;
                        let (mut dst, orig) = make_guarded_sample::<S>(
                            &mut rng, h, to_stride, prefix, suffix, max_val,
                        );
                        let by = Weight {
                            weight: w0,
                            offset: o0,
                        };
                        weighted_one(
                            &src,
                            from_stride,
                            [w, h],
                            depth,
                            denom,
                            by,
                            &mut dst[prefix..],
                            to_stride,
                        );
                        assert_guards_untouched(&dst, &orig, prefix, to_stride, w, h);
                        for y in 0..h {
                            for x in 0..w {
                                let p = src[y * from_stride + x];
                                let want = ref_weighted_one_sample(p, depth, denom, by);
                                let got = dst[prefix + y * to_stride + x].get();
                                assert_eq!(
                                    got, want,
                                    "weighted_one mismatch depth={depth} denom={denom} by={by:?} p={p}"
                                );
                            }
                        }
                    }
                }
            }

            // weighted_two across all denominators 0..=7, all sizes, extreme weights/offsets/i16s
            for &[w, h] in sizes {
                for denom in 0..=7u32 {
                    let configs = [
                        [
                            Weight { weight: -127, offset: -128 },
                            Weight { weight: -127, offset: -128 },
                        ],
                        [
                            Weight { weight: 255, offset: 127 },
                            Weight { weight: 255, offset: 127 },
                        ],
                        [
                            Weight { weight: 255, offset: 1 },
                            Weight { weight: -127, offset: 0 },
                        ], // odd offset sum
                        [
                            Weight { weight: 1, offset: -1 },
                            Weight { weight: 1, offset: 0 },
                        ], // negative odd offset sum
                        [
                            Weight { weight: 0, offset: -128 },
                            Weight { weight: 0, offset: 127 },
                        ],
                        [
                            Weight {
                                weight: rng.range_i32(-127, 255),
                                offset: rng.range_i32(-128, 127),
                            },
                            Weight {
                                weight: rng.range_i32(-127, 255),
                                offset: rng.range_i32(-128, 127),
                            },
                        ],
                    ];
                    for by in configs {
                        let from_stride = w + rng.range_usize(0, 7);
                        let to_stride = w + rng.range_usize(0, 7);
                        let prefix = 3;
                        let suffix = 3;
                        let (mut src0, _) = make_guarded_i16(&mut rng, h, from_stride, 0, 2);
                        let (mut src1, _) = make_guarded_i16(&mut rng, h, from_stride, 0, 2);
                        src0[0] = i16::MIN;
                        src1[0] = i16::MIN;
                        src0[1] = i16::MAX;
                        src1[1] = i16::MAX;
                        if h >= 2 {
                            src0[from_stride] = i16::MAX;
                            src1[from_stride] = i16::MIN;
                        }
                        let (mut dst, orig) = make_guarded_sample::<S>(
                            &mut rng, h, to_stride, prefix, suffix, max_val,
                        );
                        weighted_two(
                            [&src0, &src1],
                            from_stride,
                            [w, h],
                            depth,
                            denom,
                            by,
                            &mut dst[prefix..],
                            to_stride,
                        );
                        assert_guards_untouched(&dst, &orig, prefix, to_stride, w, h);
                        for y in 0..h {
                            for x in 0..w {
                                let p0 = src0[y * from_stride + x];
                                let p1 = src1[y * from_stride + x];
                                let want = ref_weighted_two_sample(p0, p1, depth, denom, by);
                                let got = dst[prefix + y * to_stride + x].get();
                                assert_eq!(
                                    got, want,
                                    "weighted_two mismatch depth={depth} denom={denom} by={by:?} p0={p0} p1={p1}"
                                );
                            }
                        }
                    }
                }
            }
        }
        run::<u8>(8, 0x2650_0007_1357_2468);
        run::<u16>(10, 0x2650_0008_9BDF_0246);
    }

    /// Prove exact minimum and maximum possible values of every luma (16) and chroma (64)
    /// fractional position in both 8-bit and 10-bit, verifying that `predSamplesLX - PRED_BIAS`
    /// always fits strictly inside `i16` with zero saturation and matches the literal formulas.
    #[test]
    fn prove_biased_range_all_luma_and_chroma_positions() {
        const REF_LUMA_TAPS: [[i32; 8]; 4] = [
            [0, 0, 0, 64, 0, 0, 0, 0],
            [-1, 4, -10, 58, 17, -5, 1, 0],
            [-1, 4, -11, 40, 40, -11, 4, -1],
            [0, 1, -5, 17, 58, -10, 4, -1],
        ];
        const REF_CHROMA_TAPS: [[i32; 4]; 8] = [
            [0, 64, 0, 0],
            [-2, 58, 10, -2],
            [-4, 54, 16, -2],
            [-6, 46, 28, -4],
            [-4, 36, 36, -4],
            [-4, 28, 46, -6],
            [-2, 16, 54, -4],
            [-2, 10, 58, -2],
        ];

        fn check_luma<S: Sample>(depth: u32, expect_min: i32, expect_max: i32) {
            let max_s = (1i32 << depth) - 1;
            let mut global_min = i32::MAX;
            let mut global_max = i32::MIN;
            let mut out = [0i16; 16];

            for yf in 0..4usize {
                for xf in 0..4usize {
                    let fh = REF_LUMA_TAPS[xf];
                    let fv = REF_LUMA_TAPS[yf];
                    let mut hi = vec![S::default(); 8 * 8];
                    let mut lo = vec![S::default(); 8 * 8];
                    for y in 0..8 {
                        for x in 0..8 {
                            let h_pos = fh[x] > 0;
                            let v_pos = fv[y] > 0;
                            // Maximize separable filter: align sample with sign(fh[x]) * sign(fv[y]).
                            let want_max = if yf == 0 {
                                h_pos
                            } else if xf == 0 {
                                v_pos
                            } else {
                                h_pos == v_pos
                            };
                            hi[y * 8 + x] = S::put(if want_max { max_s } else { 0 });
                            lo[y * 8 + x] = S::put(if want_max { 0 } else { max_s });
                        }
                    }
                    let p_hi = Plane {
                        data: &hi,
                        stride: 8,
                        width: 8,
                        height: 8,
                    };
                    let p_lo = Plane {
                        data: &lo,
                        stride: 8,
                        width: 8,
                        height: 8,
                    };

                    let raw_max = ref_luma_sample(&p_hi, 3, 3, xf as i32, yf as i32, depth);
                    let raw_min = ref_luma_sample(&p_lo, 3, 3, xf as i32, yf as i32, depth);
                    let biased_max = raw_max - PRED_BIAS;
                    let biased_min = raw_min - PRED_BIAS;

                    assert!(
                        (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&biased_min),
                        "luma min out of i16: depth={depth} frac=({xf},{yf}) biased_min={biased_min}"
                    );
                    assert!(
                        (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&biased_max),
                        "luma max out of i16: depth={depth} frac=({xf},{yf}) biased_max={biased_max}"
                    );

                    let at = [3 * 4 + xf as i32, 3 * 4 + yf as i32];
                    luma(&p_hi, at, [4, 4], depth, &mut out, 4);
                    assert_eq!(i32::from(out[0]), biased_max, "luma max mismatch ({xf},{yf})");
                    luma(&p_lo, at, [4, 4], depth, &mut out, 4);
                    assert_eq!(i32::from(out[0]), biased_min, "luma min mismatch ({xf},{yf})");

                    global_min = global_min.min(biased_min);
                    global_max = global_max.max(biased_max);
                }
            }
            assert_eq!(global_min, expect_min);
            assert_eq!(global_max, expect_max);
        }

        fn check_chroma<S: Sample>(depth: u32, expect_min: i32, expect_max: i32) {
            let max_s = (1i32 << depth) - 1;
            let mut global_min = i32::MAX;
            let mut global_max = i32::MIN;
            let mut out = [0i16; 4];

            for yf in 0..8usize {
                for xf in 0..8usize {
                    let fh = REF_CHROMA_TAPS[xf];
                    let fv = REF_CHROMA_TAPS[yf];
                    let mut hi = vec![S::default(); 4 * 4];
                    let mut lo = vec![S::default(); 4 * 4];
                    for y in 0..4 {
                        for x in 0..4 {
                            let h_pos = fh[x] > 0;
                            let v_pos = fv[y] > 0;
                            let want_max = if yf == 0 {
                                h_pos
                            } else if xf == 0 {
                                v_pos
                            } else {
                                h_pos == v_pos
                            };
                            hi[y * 4 + x] = S::put(if want_max { max_s } else { 0 });
                            lo[y * 4 + x] = S::put(if want_max { 0 } else { max_s });
                        }
                    }
                    let p_hi = Plane {
                        data: &hi,
                        stride: 4,
                        width: 4,
                        height: 4,
                    };
                    let p_lo = Plane {
                        data: &lo,
                        stride: 4,
                        width: 4,
                        height: 4,
                    };

                    let raw_max = ref_chroma_sample(&p_hi, 1, 1, xf as i32, yf as i32, depth);
                    let raw_min = ref_chroma_sample(&p_lo, 1, 1, xf as i32, yf as i32, depth);
                    let biased_max = raw_max - PRED_BIAS;
                    let biased_min = raw_min - PRED_BIAS;

                    assert!(
                        (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&biased_min),
                        "chroma min out of i16: depth={depth} frac=({xf},{yf}) biased_min={biased_min}"
                    );
                    assert!(
                        (i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&biased_max),
                        "chroma max out of i16: depth={depth} frac=({xf},{yf}) biased_max={biased_max}"
                    );

                    let at = [8 + xf as i32, 8 + yf as i32];
                    chroma(&p_hi, at, [2, 2], depth, &mut out, 2);
                    assert_eq!(i32::from(out[0]), biased_max, "chroma max mismatch ({xf},{yf})");
                    chroma(&p_lo, at, [2, 2], depth, &mut out, 2);
                    assert_eq!(i32::from(out[0]), biased_min, "chroma min mismatch ({xf},{yf})");

                    global_min = global_min.min(biased_min);
                    global_max = global_max.max(biased_max);
                }
            }
            assert_eq!(global_min, expect_min);
            assert_eq!(global_max, expect_max);
        }

        // Exact analytical bounds:
        // Luma 8-bit:  [-16830, 33150] - 8192 = [-25022, 24958]
        // Luma 10-bit: [-16880, 33247] - 8192 = [-25072, 25055]
        // Chroma 8-bit:  [-5897, 22216] - 8192 = [-14089, 14024]
        // Chroma 10-bit: [-5915, 22281] - 8192 = [-14107, 14089]
        check_luma::<u8>(8, -25_022, 24_958);
        check_luma::<u16>(10, -25_072, 25_055);
        check_chroma::<u8>(8, -14_089, 14_024);
        check_chroma::<u16>(10, -14_107, 14_089);
    }

    /// End-to-end verification of the adversarial luma (2, 2) checkerboard (where unbiased
    /// Eq. (8-234) reaches 33_150 in 8-bit and 33_247 in 10-bit, above i16::MAX) through
    /// `plain_one`, `plain_two`, `weighted_one`, and `weighted_two` against literal wide-i64
    /// ITU-T H.265 formulas.
    #[test]
    fn luma_j_adversarial_through_plain_and_weighted_two() {
        fn run<S: Sample>(depth: u32, expect_hi: i64, expect_lo: i64) {
            let max_s = (1i32 << depth) - 1;
            let pos = [false, true, false, true, true, false, true, false];
            let mut hi_data = vec![S::default(); 8 * 8];
            let mut lo_data = vec![S::default(); 8 * 8];
            for y in 0..8 {
                for x in 0..8 {
                    let high = pos[y] == pos[x];
                    hi_data[y * 8 + x] = S::put(if high { max_s } else { 0 });
                    lo_data[y * 8 + x] = S::put(if high { 0 } else { max_s });
                }
            }
            let p_hi = Plane {
                data: &hi_data,
                stride: 8,
                width: 8,
                height: 8,
            };
            let p_lo = Plane {
                data: &lo_data,
                stride: 8,
                width: 8,
                height: 8,
            };

            let raw_hi = i64::from(ref_luma_sample(&p_hi, 3, 3, 2, 2, depth));
            let raw_lo = i64::from(ref_luma_sample(&p_lo, 3, 3, 2, 2, depth));
            assert_eq!(raw_hi, expect_hi);
            assert_eq!(raw_lo, expect_lo);

            let at = [3 * 4 + 2, 3 * 4 + 2];
            let mut pred_hi = [0i16; 16];
            let mut pred_lo = [0i16; 16];
            luma(&p_hi, at, [4, 4], depth, &mut pred_hi, 4);
            luma(&p_lo, at, [4, 4], depth, &mut pred_lo, 4);
            assert_eq!(i64::from(pred_hi[0]) + i64::from(PRED_BIAS), raw_hi);
            assert_eq!(i64::from(pred_lo[0]) + i64::from(PRED_BIAS), raw_lo);

            let mut out = [S::default(); 16];

            // plain_one on both extremes
            plain_one(&pred_hi, 4, [4, 4], depth, &mut out, 4);
            assert_eq!(out[0].get(), ref_plain_one_unbiased(raw_hi, depth));
            plain_one(&pred_lo, 4, [4, 4], depth, &mut out, 4);
            assert_eq!(out[0].get(), ref_plain_one_unbiased(raw_lo, depth));

            // plain_two on all 4 combinations — note (hi, lo) lands strictly inside the dynamic
            // range (~128 for 8-bit, 512 for 10-bit), so any i16 saturation would corrupt it.
            let pairs = [
                (&pred_hi, raw_hi, &pred_lo, raw_lo),
                (&pred_lo, raw_lo, &pred_hi, raw_hi),
                (&pred_hi, raw_hi, &pred_hi, raw_hi),
                (&pred_lo, raw_lo, &pred_lo, raw_lo),
            ];
            for &(b0, r0, b1, r1) in &pairs {
                plain_two([b0, b1], 4, [4, 4], depth, &mut out, 4);
                let want = ref_plain_two_unbiased(r0, r1, depth);
                assert_eq!(out[0].get(), want, "plain_two adversarial mismatch depth={depth}");
            }

            // weighted_one and weighted_two across all denominators 0..=7 and varied weights/offsets
            let weight_pairs = [
                [Weight { weight: 1, offset: 0 }, Weight { weight: 1, offset: 0 }],
                [Weight { weight: 64, offset: 0 }, Weight { weight: 64, offset: 0 }],
                [Weight { weight: 128, offset: -5 }, Weight { weight: 128, offset: 4 }],
                [Weight { weight: 32, offset: 1 }, Weight { weight: 96, offset: 0 }],
                [Weight { weight: 255, offset: -128 }, Weight { weight: 255, offset: 127 }],
                [Weight { weight: -127, offset: 127 }, Weight { weight: 128, offset: -64 }],
                [Weight { weight: 17, offset: 3 }, Weight { weight: -19, offset: -2 }],
            ];
            for denom in 0..=7u32 {
                for &by in &weight_pairs {
                    weighted_one(&pred_hi, 4, [4, 4], depth, denom, by[0], &mut out, 4);
                    assert_eq!(
                        out[0].get(),
                        ref_weighted_one_unbiased(raw_hi, depth, denom, by[0]),
                        "weighted_one hi mismatch depth={depth} denom={denom} by={:?}",
                        by[0]
                    );
                    weighted_one(&pred_lo, 4, [4, 4], depth, denom, by[1], &mut out, 4);
                    assert_eq!(
                        out[0].get(),
                        ref_weighted_one_unbiased(raw_lo, depth, denom, by[1]),
                        "weighted_one lo mismatch depth={depth} denom={denom} by={:?}",
                        by[1]
                    );
                    for &(b0, r0, b1, r1) in &pairs {
                        weighted_two([b0, b1], 4, [4, 4], depth, denom, by, &mut out, 4);
                        let want = ref_weighted_two_unbiased(r0, r1, depth, denom, by);
                        assert_eq!(
                            out[0].get(),
                            want,
                            "weighted_two adversarial mismatch depth={depth} denom={denom} by={by:?}"
                        );
                    }
                }
            }
        }

        run::<u8>(8, 33_150, -16_830);
        run::<u16>(10, 33_247, -16_880);
    }

    #[test]
    fn damaged_stream_extremes_no_panic_or_overflow() {
        let data8 = vec![255u8; 16 * 16];
        let plane8 = Plane {
            data: &data8,
            stride: 16,
            width: 8,
            height: 8,
        };
        let data16 = vec![u16::MAX; 16 * 16];
        let plane16 = Plane {
            data: &data16,
            stride: 16,
            width: 8,
            height: 8,
        };
        let extreme_coords = [
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + 2,
            i32::MIN + 3,
            -(1 << 20),
            -1,
            0,
            1,
            1 << 20,
            i32::MAX - 3,
            i32::MAX - 2,
            i32::MAX - 1,
            i32::MAX,
        ];
        let mut dst_luma = vec![0i16; 64 * 64];
        let mut dst_chroma = vec![0i16; 32 * 32];
        for &ax in &extreme_coords {
            for &ay in &extreme_coords {
                luma(&plane8, [ax, ay], [16, 16], 8, &mut dst_luma, 16);
                luma(&plane16, [ax, ay], [16, 16], 10, &mut dst_luma, 16);
                chroma(&plane8, [ax, ay], [8, 8], 8, &mut dst_chroma, 8);
                chroma(&plane16, [ax, ay], [8, 8], 10, &mut dst_chroma, 8);
            }
        }
        // Also exercise max 64x64 luma and 32x32 chroma at extreme out-of-bounds coordinates.
        luma(&plane16, [i32::MIN, i32::MAX], [64, 64], 10, &mut dst_luma, 64);
        chroma(&plane16, [i32::MAX, i32::MIN], [32, 32], 10, &mut dst_chroma, 32);

        // Extreme weights, offsets, denominators, and i16 inputs for all four weighting functions.
        let src_min = vec![i16::MIN; 16 * 16];
        let src_max = vec![i16::MAX; 16 * 16];
        let mut out16 = vec![0u16; 16 * 16];
        plain_one(&src_min, 16, [16, 16], 10, &mut out16, 16);
        plain_one(&src_max, 16, [16, 16], 10, &mut out16, 16);
        plain_two([&src_min, &src_min], 16, [16, 16], 10, &mut out16, 16);
        plain_two([&src_max, &src_max], 16, [16, 16], 10, &mut out16, 16);

        let extreme_vals = [i32::MIN, -1_000_000, -128, 0, 255, 1_000_000, i32::MAX];
        let extreme_denoms = [0u32, 1, 7, 8, 31, 58, 59, 60, 64, 127, u32::MAX];
        for &denom in &extreme_denoms {
            for &w in &extreme_vals {
                for &o in &extreme_vals {
                    let by = Weight { weight: w, offset: o };
                    weighted_one(&src_min, 4, [4, 4], 10, denom, by, &mut out16, 4);
                    assert!(out16[0] <= 1023);
                    weighted_one(&src_max, 4, [4, 4], 10, denom, by, &mut out16, 4);
                    assert!(out16[0] <= 1023);
                    weighted_two(
                        [&src_min, &src_max],
                        4,
                        [4, 4],
                        10,
                        denom,
                        [by, by],
                        &mut out16,
                        4,
                    );
                    assert!(out16[0] <= 1023);
                }
            }
        }
    }

    #[test]
    fn clip_coord_invariant_bounds() {
        for len in [1usize, 4, 8, 16, 1920, 4096] {
            for c in [
                i64::MIN,
                -1_000_000,
                -1,
                0,
                1,
                len as i64 - 1,
                len as i64,
                1_000_000,
                i64::MAX,
            ] {
                let idx = clip_coord(c, len);
                assert!(idx < len, "clip_coord({c}, {len}) = {idx} out of bounds");
            }
            assert_eq!(clip_coord(i64::MIN, len), 0);
            assert_eq!(clip_coord(0, len), 0);
            assert_eq!(clip_coord(i64::MAX, len), len - 1);
        }
    }

    #[test]
    #[ignore]
    fn bench_hevc_motion() {
        let mut rng = Rng::new(0xBEEF_2650_0000_0001);
        let width = 1920usize;
        let height = 1080usize;
        let stride = 1920usize;
        let mut data8 = vec![0u8; stride * height];
        let mut data16 = vec![0u16; stride * height];
        for i in 0..data8.len() {
            let v = rng.next_u64();
            data8[i] = v as u8;
            data16[i] = (v & 1023) as u16;
        }
        let plane8 = Plane {
            data: &data8,
            stride,
            width,
            height,
        };
        let plane16 = Plane {
            data: &data16,
            stride,
            width,
            height,
        };

        let cases: &[(&str, [i32; 2])] = &[
            ("whole (0,0)", [0, 0]),
            ("half-h (2,0)", [2, 0]),
            ("half-v (0,2)", [0, 2]),
            ("half-hv (2,2)", [2, 2]),
            ("diag (1,1)", [1, 1]),
            ("diag (3,3)", [3, 3]),
        ];

        let mut dst = [0i16; 64 * 64];
        for &(sz, iters) in &[(16usize, 100_000usize), (32, 30_000), (64, 10_000)] {
            println!("--- 8-bit luma {sz}x{sz} ({iters} iters, interior) ---");
            for &(name, frac) in cases {
                let t0 = Instant::now();
                for i in 0..iters {
                    let x = ((i * 17) % (width - 80) + 8) as i32;
                    let y = ((i * 13) % (height - 80) + 8) as i32;
                    let at = [x * 4 + frac[0], y * 4 + frac[1]];
                    luma(
                        black_box(&plane8),
                        black_box(at),
                        [sz, sz],
                        8,
                        black_box(&mut dst),
                        sz,
                    );
                }
                let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
                println!("  {name:16}: {ns:8.1} ns/block");
            }
            println!("--- 10-bit luma {sz}x{sz} ({iters} iters, interior) ---");
            for &(name, frac) in cases {
                let t0 = Instant::now();
                for i in 0..iters {
                    let x = ((i * 17) % (width - 80) + 8) as i32;
                    let y = ((i * 13) % (height - 80) + 8) as i32;
                    let at = [x * 4 + frac[0], y * 4 + frac[1]];
                    luma(
                        black_box(&plane16),
                        black_box(at),
                        [sz, sz],
                        10,
                        black_box(&mut dst),
                        sz,
                    );
                }
                let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
                println!("  {name:16}: {ns:8.1} ns/block");
            }
        }
    }
}
