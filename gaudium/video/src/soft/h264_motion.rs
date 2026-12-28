//! Sample interpolation and weighted prediction for ITU-T H.264 progressive 4:2:0 / monochrome
//! pictures (8-bit and 10-bit).
//!
//! Covers ITU-T Rec. H.264 (08/2021) clauses 8.4.2.2, 8.4.2.2.1, 8.4.2.2.2, 8.4.2.3, 8.4.2.3.1,
//! 8.4.2.3.2, 8.4.3, and 8.4.1.2.3 (Equations 8-197, 8-198, 8-201, 8-202).

#![forbid(unsafe_code)]

use super::{Plane, Sample};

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

const LUMA_PATCH_STRIDE: usize = 21;
const CHROMA_PATCH_STRIDE: usize = 9;

#[inline(always)]
fn fir6(s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32) -> i32 {
    (s0 + s5) + ((s2 + s3) * 4 - (s1 + s4)) * 5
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

fn luma_horiz_w<S: Sample, const W: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    x_frac: u32,
    max_val: i32,
    to: &mut [S],
    stride: usize,
) {
    match x_frac {
        2 => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + W + 5];
                let d = &mut to[y * stride..y * stride + W];
                let (s0, s1, s2, s3, s4, s5) = (
                    &s[0..W],
                    &s[1..W + 1],
                    &s[2..W + 2],
                    &s[3..W + 3],
                    &s[4..W + 4],
                    &s[5..W + 5],
                );
                for x in 0..W {
                    let sum = fir6(
                        s0[x].get(),
                        s1[x].get(),
                        s2[x].get(),
                        s3[x].get(),
                        s4[x].get(),
                        s5[x].get(),
                    );
                    d[x] = S::put(((sum + 16) >> 5).clamp(0, max_val));
                }
            }
        }
        1 => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + W + 5];
                let d = &mut to[y * stride..y * stride + W];
                let (s0, s1, s2, s3, s4, s5) = (
                    &s[0..W],
                    &s[1..W + 1],
                    &s[2..W + 2],
                    &s[3..W + 3],
                    &s[4..W + 4],
                    &s[5..W + 5],
                );
                for x in 0..W {
                    let g = s2[x].get();
                    let sum = fir6(
                        s0[x].get(),
                        s1[x].get(),
                        g,
                        s3[x].get(),
                        s4[x].get(),
                        s5[x].get(),
                    );
                    let b = ((sum + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((g + b + 1) >> 1);
                }
            }
        }
        _ => {
            for y in 0..h {
                let s = &src[y * src_stride..y * src_stride + W + 5];
                let d = &mut to[y * stride..y * stride + W];
                let (s0, s1, s2, s3, s4, s5) = (
                    &s[0..W],
                    &s[1..W + 1],
                    &s[2..W + 2],
                    &s[3..W + 3],
                    &s[4..W + 4],
                    &s[5..W + 5],
                );
                for x in 0..W {
                    let hv = s3[x].get();
                    let sum = fir6(
                        s0[x].get(),
                        s1[x].get(),
                        s2[x].get(),
                        hv,
                        s4[x].get(),
                        s5[x].get(),
                    );
                    let b = ((sum + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((hv + b + 1) >> 1);
                }
            }
        }
    }
}

fn luma_vert_w<S: Sample, const W: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    y_frac: u32,
    max_val: i32,
    to: &mut [S],
    stride: usize,
) {
    match y_frac {
        2 => {
            for y in 0..h {
                let r0 = &src[y * src_stride..y * src_stride + W];
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + W];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + W];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + W];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + W];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + W];
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let sum = fir6(
                        r0[x].get(),
                        r1[x].get(),
                        r2[x].get(),
                        r3[x].get(),
                        r4[x].get(),
                        r5[x].get(),
                    );
                    d[x] = S::put(((sum + 16) >> 5).clamp(0, max_val));
                }
            }
        }
        1 => {
            for y in 0..h {
                let r0 = &src[y * src_stride..y * src_stride + W];
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + W];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + W];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + W];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + W];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + W];
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let g = r2[x].get();
                    let sum = fir6(
                        r0[x].get(),
                        r1[x].get(),
                        g,
                        r3[x].get(),
                        r4[x].get(),
                        r5[x].get(),
                    );
                    let hv = ((sum + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((g + hv + 1) >> 1);
                }
            }
        }
        _ => {
            for y in 0..h {
                let r0 = &src[y * src_stride..y * src_stride + W];
                let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + W];
                let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + W];
                let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + W];
                let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + W];
                let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + W];
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let m = r3[x].get();
                    let sum = fir6(
                        r0[x].get(),
                        r1[x].get(),
                        r2[x].get(),
                        m,
                        r4[x].get(),
                        r5[x].get(),
                    );
                    let hv = ((sum + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((m + hv + 1) >> 1);
                }
            }
        }
    }
}

fn luma_hv_w<S: Sample, const W: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    y_frac: u32,
    max_val: i32,
    to: &mut [S],
    stride: usize,
) {
    let mut htmp = [[0i32; W]; 21];
    for r in 0..h + 5 {
        let s = &src[r * src_stride..r * src_stride + W + 5];
        let (s0, s1, s2, s3, s4, s5) = (
            &s[0..W],
            &s[1..W + 1],
            &s[2..W + 2],
            &s[3..W + 3],
            &s[4..W + 4],
            &s[5..W + 5],
        );
        let dst = &mut htmp[r];
        for x in 0..W {
            dst[x] = fir6(
                s0[x].get(),
                s1[x].get(),
                s2[x].get(),
                s3[x].get(),
                s4[x].get(),
                s5[x].get(),
            );
        }
    }

    match y_frac {
        2 => {
            for y in 0..h {
                let (r0, r1, r2, r3, r4, r5) = (
                    &htmp[y],
                    &htmp[y + 1],
                    &htmp[y + 2],
                    &htmp[y + 3],
                    &htmp[y + 4],
                    &htmp[y + 5],
                );
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let j1 = fir6(r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]);
                    d[x] = S::put(((j1 + 512) >> 10).clamp(0, max_val));
                }
            }
        }
        1 => {
            for y in 0..h {
                let (r0, r1, r2, r3, r4, r5) = (
                    &htmp[y],
                    &htmp[y + 1],
                    &htmp[y + 2],
                    &htmp[y + 3],
                    &htmp[y + 4],
                    &htmp[y + 5],
                );
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let j1 = fir6(r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]);
                    let j = ((j1 + 512) >> 10).clamp(0, max_val);
                    let b = ((r2[x] + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((b + j + 1) >> 1);
                }
            }
        }
        _ => {
            for y in 0..h {
                let (r0, r1, r2, r3, r4, r5) = (
                    &htmp[y],
                    &htmp[y + 1],
                    &htmp[y + 2],
                    &htmp[y + 3],
                    &htmp[y + 4],
                    &htmp[y + 5],
                );
                let d = &mut to[y * stride..y * stride + W];
                for x in 0..W {
                    let j1 = fir6(r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]);
                    let j = ((j1 + 512) >> 10).clamp(0, max_val);
                    let s = ((r3[x] + 16) >> 5).clamp(0, max_val);
                    d[x] = S::put((j + s + 1) >> 1);
                }
            }
        }
    }
}

fn luma_vh_side_w<S: Sample, const W: usize, const P: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    x_frac: u32,
    max_val: i32,
    to: &mut [S],
    stride: usize,
) {
    let mut vrow = [0i32; P];
    for y in 0..h {
        let r0 = &src[y * src_stride..y * src_stride + P];
        let r1 = &src[(y + 1) * src_stride..(y + 1) * src_stride + P];
        let r2 = &src[(y + 2) * src_stride..(y + 2) * src_stride + P];
        let r3 = &src[(y + 3) * src_stride..(y + 3) * src_stride + P];
        let r4 = &src[(y + 4) * src_stride..(y + 4) * src_stride + P];
        let r5 = &src[(y + 5) * src_stride..(y + 5) * src_stride + P];
        for c in 0..P {
            vrow[c] = fir6(
                r0[c].get(),
                r1[c].get(),
                r2[c].get(),
                r3[c].get(),
                r4[c].get(),
                r5[c].get(),
            );
        }
        let d = &mut to[y * stride..y * stride + W];
        let (v0, v1, v2, v3, v4, v5) = (
            &vrow[0..W],
            &vrow[1..W + 1],
            &vrow[2..W + 2],
            &vrow[3..W + 3],
            &vrow[4..W + 4],
            &vrow[5..W + 5],
        );
        let side_src = if x_frac == 1 { v2 } else { v3 };
        for x in 0..W {
            let j1 = fir6(v0[x], v1[x], v2[x], v3[x], v4[x], v5[x]);
            let j = ((j1 + 512) >> 10).clamp(0, max_val);
            let side = ((side_src[x] + 16) >> 5).clamp(0, max_val);
            d[x] = S::put((side + j + 1) >> 1);
        }
    }
}

fn luma_diag_w<S: Sample, const W: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    x_frac: u32,
    y_frac: u32,
    max_val: i32,
    to: &mut [S],
    stride: usize,
) {
    let hy = if y_frac == 1 { 2 } else { 3 };
    let vx = if x_frac == 1 { 2 } else { 3 };
    for y in 0..h {
        let rh = &src[(y + hy) * src_stride..(y + hy) * src_stride + W + 5];
        let (h0, h1, h2, h3, h4, h5) = (
            &rh[0..W],
            &rh[1..W + 1],
            &rh[2..W + 2],
            &rh[3..W + 3],
            &rh[4..W + 4],
            &rh[5..W + 5],
        );
        let r0 = &src[y * src_stride + vx..y * src_stride + vx + W];
        let r1 = &src[(y + 1) * src_stride + vx..(y + 1) * src_stride + vx + W];
        let r2 = &src[(y + 2) * src_stride + vx..(y + 2) * src_stride + vx + W];
        let r3 = &src[(y + 3) * src_stride + vx..(y + 3) * src_stride + vx + W];
        let r4 = &src[(y + 4) * src_stride + vx..(y + 4) * src_stride + vx + W];
        let r5 = &src[(y + 5) * src_stride + vx..(y + 5) * src_stride + vx + W];
        let d = &mut to[y * stride..y * stride + W];
        for x in 0..W {
            let h_sum = fir6(
                h0[x].get(),
                h1[x].get(),
                h2[x].get(),
                h3[x].get(),
                h4[x].get(),
                h5[x].get(),
            );
            let v_sum = fir6(
                r0[x].get(),
                r1[x].get(),
                r2[x].get(),
                r3[x].get(),
                r4[x].get(),
                r5[x].get(),
            );
            let h_half = ((h_sum + 16) >> 5).clamp(0, max_val);
            let v_half = ((v_sum + 16) >> 5).clamp(0, max_val);
            d[x] = S::put((h_half + v_half + 1) >> 1);
        }
    }
}

/// Clauses 8.4.2.2 (positions, clipping at the picture edge) and 8.4.2.2.1 (luma samples).
/// `at`: x and y of the block's first sample in the reference picture, in quarter samples, vector
/// already added. Any `i32` in -2^20..2^20 can come, also far outside of the picture.
/// `size`: width and height, each 4, 8 or 16. `depth`: 8 or 10.
/// `to`: the block's first sample is `to[0]`, rows are `stride` apart; nothing else in it may change.
pub fn luma<S: Sample>(
    from: &Plane<S>,
    at: [i32; 2],
    size: [usize; 2],
    depth: u32,
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    if w == 0 || h == 0 || from.width == 0 || from.height == 0 {
        return;
    }
    debug_assert!(matches!(w, 4 | 8 | 16) && matches!(h, 4 | 8 | 16));

    let x_int = i64::from(at[0] >> 2);
    let y_int = i64::from(at[1] >> 2);
    let x_frac = (at[0] & 3) as u32;
    let y_frac = (at[1] & 3) as u32;
    let max_val = max_sample_value(depth);

    match (x_frac, y_frac) {
        // Whole-sample position G: direct row copies when strictly inside the plane.
        (0, 0) => {
            if is_interior(x_int, y_int, w, h, from.width, from.height) {
                let x0 = x_int as usize;
                let y0 = y_int as usize;
                for y in 0..h {
                    let src_off = (y0 + y) * from.stride + x0;
                    to[y * stride..y * stride + w]
                        .copy_from_slice(&from.data[src_off..src_off + w]);
                }
            } else {
                let mut cx = [0usize; 16];
                for x in 0..w {
                    cx[x] = clip_coord(x_int + x as i64, from.width);
                }
                for y in 0..h {
                    let ry = clip_coord(y_int + y as i64, from.height);
                    let src_row = &from.data[ry * from.stride..ry * from.stride + from.width];
                    let dst_row = &mut to[y * stride..y * stride + w];
                    for x in 0..w {
                        dst_row[x] = src_row[cx[x]];
                    }
                }
            }
        }
        // Horizontal half-pel b, and quarter-pels a = avg(G, b), c = avg(H, b)
        (1..=3, 0) => {
            let (rx0, ry0, pw, ph) = (x_int - 2, y_int, w + 5, h);
            let mut run = |src: &[S], src_stride: usize| match w {
                16 => luma_horiz_w::<S, 16>(src, src_stride, h, x_frac, max_val, to, stride),
                8 => luma_horiz_w::<S, 8>(src, src_stride, h, x_frac, max_val, to, stride),
                4 => luma_horiz_w::<S, 4>(src, src_stride, h, x_frac, max_val, to, stride),
                _ => unreachable!(),
            };
            if is_interior(rx0, ry0, pw, ph, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                run(&from.data[off..], from.stride);
            } else {
                let mut patch = [S::default(); LUMA_PATCH_STRIDE * 16];
                fill_patch(from, rx0, ry0, pw, ph, &mut patch, LUMA_PATCH_STRIDE);
                run(&patch, LUMA_PATCH_STRIDE);
            }
        }
        // Vertical half-pel h, and quarter-pels d = avg(G, h), n = avg(M, h)
        (0, 1..=3) => {
            let (rx0, ry0, pw, ph) = (x_int, y_int - 2, w, h + 5);
            let mut run = |src: &[S], src_stride: usize| match w {
                16 => luma_vert_w::<S, 16>(src, src_stride, h, y_frac, max_val, to, stride),
                8 => luma_vert_w::<S, 8>(src, src_stride, h, y_frac, max_val, to, stride),
                4 => luma_vert_w::<S, 4>(src, src_stride, h, y_frac, max_val, to, stride),
                _ => unreachable!(),
            };
            if is_interior(rx0, ry0, pw, ph, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                run(&from.data[off..], from.stride);
            } else {
                let mut patch = [S::default(); LUMA_PATCH_STRIDE * 21];
                fill_patch(from, rx0, ry0, pw, ph, &mut patch, LUMA_PATCH_STRIDE);
                run(&patch, LUMA_PATCH_STRIDE);
            }
        }
        // Center half-pel j, and quarter-pels f = avg(b, j), q = avg(j, s)
        (2, 1..=3) => {
            let (rx0, ry0, pw, ph) = (x_int - 2, y_int - 2, w + 5, h + 5);
            let mut run = |src: &[S], src_stride: usize| match w {
                16 => luma_hv_w::<S, 16>(src, src_stride, h, y_frac, max_val, to, stride),
                8 => luma_hv_w::<S, 8>(src, src_stride, h, y_frac, max_val, to, stride),
                4 => luma_hv_w::<S, 4>(src, src_stride, h, y_frac, max_val, to, stride),
                _ => unreachable!(),
            };
            if is_interior(rx0, ry0, pw, ph, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                run(&from.data[off..], from.stride);
            } else {
                let mut patch = [S::default(); LUMA_PATCH_STRIDE * 21];
                fill_patch(from, rx0, ry0, pw, ph, &mut patch, LUMA_PATCH_STRIDE);
                run(&patch, LUMA_PATCH_STRIDE);
            }
        }
        // Quarter-pels i = avg(h, j) and k = avg(j, m)
        (1 | 3, 2) => {
            let (rx0, ry0, pw, ph) = (x_int - 2, y_int - 2, w + 5, h + 5);
            let mut run = |src: &[S], src_stride: usize| match w {
                16 => luma_vh_side_w::<S, 16, 21>(src, src_stride, h, x_frac, max_val, to, stride),
                8 => luma_vh_side_w::<S, 8, 13>(src, src_stride, h, x_frac, max_val, to, stride),
                4 => luma_vh_side_w::<S, 4, 9>(src, src_stride, h, x_frac, max_val, to, stride),
                _ => unreachable!(),
            };
            if is_interior(rx0, ry0, pw, ph, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                run(&from.data[off..], from.stride);
            } else {
                let mut patch = [S::default(); LUMA_PATCH_STRIDE * 21];
                fill_patch(from, rx0, ry0, pw, ph, &mut patch, LUMA_PATCH_STRIDE);
                run(&patch, LUMA_PATCH_STRIDE);
            }
        }
        // Diagonal quarter-pels e = avg(b, h), g = avg(b, m), p = avg(h, s), r = avg(m, s)
        (1 | 3, 1 | 3) => {
            let (rx0, ry0, pw, ph) = (x_int - 2, y_int - 2, w + 5, h + 5);
            let mut run = |src: &[S], src_stride: usize| match w {
                16 => luma_diag_w::<S, 16>(src, src_stride, h, x_frac, y_frac, max_val, to, stride),
                8 => luma_diag_w::<S, 8>(src, src_stride, h, x_frac, y_frac, max_val, to, stride),
                4 => luma_diag_w::<S, 4>(src, src_stride, h, x_frac, y_frac, max_val, to, stride),
                _ => unreachable!(),
            };
            if is_interior(rx0, ry0, pw, ph, from.width, from.height) {
                let off = ry0 as usize * from.stride + rx0 as usize;
                run(&from.data[off..], from.stride);
            } else {
                let mut patch = [S::default(); LUMA_PATCH_STRIDE * 21];
                fill_patch(from, rx0, ry0, pw, ph, &mut patch, LUMA_PATCH_STRIDE);
                run(&patch, LUMA_PATCH_STRIDE);
            }
        }
        _ => unreachable!(),
    }
}

fn chroma_w<S: Sample, const W: usize>(
    src: &[S],
    src_stride: usize,
    h: usize,
    x_frac: i32,
    y_frac: i32,
    to: &mut [S],
    stride: usize,
) {
    if y_frac == 0 {
        let w0 = 8 - x_frac;
        let w1 = x_frac;
        for y in 0..h {
            let r = &src[y * src_stride..y * src_stride + W + 1];
            let (a, b) = (&r[0..W], &r[1..W + 1]);
            let d = &mut to[y * stride..y * stride + W];
            for x in 0..W {
                d[x] = S::put((w0 * a[x].get() + w1 * b[x].get() + 4) >> 3);
            }
        }
    } else if x_frac == 0 {
        let w0 = 8 - y_frac;
        let w1 = y_frac;
        for y in 0..h {
            let ra = &src[y * src_stride..y * src_stride + W];
            let rc = &src[(y + 1) * src_stride..(y + 1) * src_stride + W];
            let d = &mut to[y * stride..y * stride + W];
            for x in 0..W {
                d[x] = S::put((w0 * ra[x].get() + w1 * rc[x].get() + 4) >> 3);
            }
        }
    } else {
        let w00 = (8 - x_frac) * (8 - y_frac);
        let w01 = x_frac * (8 - y_frac);
        let w10 = (8 - x_frac) * y_frac;
        let w11 = x_frac * y_frac;
        for y in 0..h {
            let ra = &src[y * src_stride..y * src_stride + W + 1];
            let rc = &src[(y + 1) * src_stride..(y + 1) * src_stride + W + 1];
            let (a, b) = (&ra[0..W], &ra[1..W + 1]);
            let (c, dd) = (&rc[0..W], &rc[1..W + 1]);
            let dst = &mut to[y * stride..y * stride + W];
            for x in 0..W {
                let v = (w00 * a[x].get()
                    + w01 * b[x].get()
                    + w10 * c[x].get()
                    + w11 * dd[x].get()
                    + 32)
                    >> 6;
                dst[x] = S::put(v);
            }
        }
    }
}

/// Clause 8.4.2.2.2. `at` is in eighth samples of the chroma plane; `size` is 2, 4 or 8 each.
pub fn chroma<S: Sample>(
    from: &Plane<S>,
    at: [i32; 2],
    size: [usize; 2],
    to: &mut [S],
    stride: usize,
) {
    let [w, h] = size;
    if w == 0 || h == 0 || from.width == 0 || from.height == 0 {
        return;
    }
    debug_assert!(matches!(w, 2 | 4 | 8) && matches!(h, 2 | 4 | 8));

    let x_int = i64::from(at[0] >> 3);
    let y_int = i64::from(at[1] >> 3);
    let x_frac = at[0] & 7;
    let y_frac = at[1] & 7;

    if x_frac == 0 && y_frac == 0 {
        if is_interior(x_int, y_int, w, h, from.width, from.height) {
            let x0 = x_int as usize;
            let y0 = y_int as usize;
            for y in 0..h {
                let src_off = (y0 + y) * from.stride + x0;
                to[y * stride..y * stride + w].copy_from_slice(&from.data[src_off..src_off + w]);
            }
        } else {
            let mut cx = [0usize; 8];
            for x in 0..w {
                cx[x] = clip_coord(x_int + x as i64, from.width);
            }
            for y in 0..h {
                let ry = clip_coord(y_int + y as i64, from.height);
                let src_row = &from.data[ry * from.stride..ry * from.stride + from.width];
                let dst_row = &mut to[y * stride..y * stride + w];
                for x in 0..w {
                    dst_row[x] = src_row[cx[x]];
                }
            }
        }
        return;
    }

    let pw = w + usize::from(x_frac != 0);
    let ph = h + usize::from(y_frac != 0);
    let mut run = |src: &[S], src_stride: usize| match w {
        8 => chroma_w::<S, 8>(src, src_stride, h, x_frac, y_frac, to, stride),
        4 => chroma_w::<S, 4>(src, src_stride, h, x_frac, y_frac, to, stride),
        2 => chroma_w::<S, 2>(src, src_stride, h, x_frac, y_frac, to, stride),
        _ => unreachable!(),
    };
    if is_interior(x_int, y_int, pw, ph, from.width, from.height) {
        let off = y_int as usize * from.stride + x_int as usize;
        run(&from.data[off..], from.stride);
    } else {
        let mut patch = [S::default(); CHROMA_PATCH_STRIDE * CHROMA_PATCH_STRIDE];
        fill_patch(from, x_int, y_int, pw, ph, &mut patch, CHROMA_PATCH_STRIDE);
        run(&patch, CHROMA_PATCH_STRIDE);
    }
}

fn average_w<S: Sample, const W: usize>(
    to: &mut [S],
    stride: usize,
    other: &[S],
    other_stride: usize,
    h: usize,
) {
    for y in 0..h {
        let d = &mut to[y * stride..y * stride + W];
        let s = &other[y * other_stride..y * other_stride + W];
        for x in 0..W {
            d[x] = S::put((d[x].get() + s[x].get() + 1) >> 1);
        }
    }
}

/// Clause 8.4.2.3.1, two predictions: `to` becomes the default average of `to` and `other`.
/// Widths and heights 2, 4, 8 or 16. The two have strides of their own.
pub fn average<S: Sample>(
    to: &mut [S],
    stride: usize,
    other: &[S],
    other_stride: usize,
    size: [usize; 2],
) {
    let [w, h] = size;
    match w {
        16 => average_w::<S, 16>(to, stride, other, other_stride, h),
        8 => average_w::<S, 8>(to, stride, other, other_stride, h),
        4 => average_w::<S, 4>(to, stride, other, other_stride, h),
        2 => average_w::<S, 2>(to, stride, other, other_stride, h),
        _ => {
            for y in 0..h {
                let dst_row = &mut to[y * stride..y * stride + w];
                let src_row = &other[y * other_stride..y * other_stride + w];
                for x in 0..w {
                    dst_row[x] = S::put((dst_row[x].get() + src_row[x].get() + 1) >> 1);
                }
            }
        }
    }
}

fn weight_one_fast_w<S: Sample, const W: usize>(
    to: &mut [S],
    stride: usize,
    h: usize,
    log: u32,
    weight: i32,
    scaled_offset: i32,
    max_val: i32,
) {
    if log >= 1 {
        let round = 1i32 << (log - 1);
        for y in 0..h {
            let d = &mut to[y * stride..y * stride + W];
            for x in 0..W {
                let v = (((d[x].get() * weight + round) >> log) + scaled_offset).clamp(0, max_val);
                d[x] = S::put(v);
            }
        }
    } else {
        for y in 0..h {
            let d = &mut to[y * stride..y * stride + W];
            for x in 0..W {
                let v = (d[x].get() * weight + scaled_offset).clamp(0, max_val);
                d[x] = S::put(v);
            }
        }
    }
}

/// Clause 8.4.2.3.2, one prediction. `log` is logWD (0..=7), `weight` -128..=127 (or 128 when
/// inferred as 2^7 per clause 7.4.3.2), `offset` as sent in the slice header (-128..=127): scaling
/// it by the bit depth belongs in here.
pub fn weight_one<S: Sample>(
    to: &mut [S],
    stride: usize,
    size: [usize; 2],
    log: u32,
    weight: i32,
    offset: i32,
    depth: u32,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let depth_shift = depth.saturating_sub(8).min(8);

    if (-1024..=1024).contains(&weight) && (-1024..=1024).contains(&offset) && log <= 7 {
        let scaled_offset = offset << depth_shift;
        match w {
            16 => weight_one_fast_w::<S, 16>(to, stride, h, log, weight, scaled_offset, max_val),
            8 => weight_one_fast_w::<S, 8>(to, stride, h, log, weight, scaled_offset, max_val),
            4 => weight_one_fast_w::<S, 4>(to, stride, h, log, weight, scaled_offset, max_val),
            2 => weight_one_fast_w::<S, 2>(to, stride, h, log, weight, scaled_offset, max_val),
            _ => {
                let round = if log >= 1 { 1i32 << (log - 1) } else { 0 };
                for y in 0..h {
                    let dst_row = &mut to[y * stride..y * stride + w];
                    for x in 0..w {
                        let p = dst_row[x].get();
                        let v = if log >= 1 {
                            (((p * weight + round) >> log) + scaled_offset).clamp(0, max_val)
                        } else {
                            (p * weight + scaled_offset).clamp(0, max_val)
                        };
                        dst_row[x] = S::put(v);
                    }
                }
            }
        }
    } else {
        let scaled_offset = i128::from(offset) << depth_shift;
        let w128 = i128::from(weight);
        let max128 = i128::from(max_val);
        for y in 0..h {
            let dst_row = &mut to[y * stride..y * stride + w];
            for x in 0..w {
                let p = i128::from(dst_row[x].get());
                let prod = p * w128;
                let weighted = if log == 0 {
                    prod
                } else if log >= 64 {
                    0
                } else {
                    (prod + (1i128 << (log - 1))) >> log
                };
                let v = (weighted + scaled_offset).clamp(0, max128) as i32;
                dst_row[x] = S::put(v);
            }
        }
    }
}

fn weight_two_fast_w<S: Sample, const W: usize>(
    to: &mut [S],
    stride: usize,
    other: &[S],
    other_stride: usize,
    h: usize,
    w0: i32,
    w1: i32,
    bias: i32,
    shift: u32,
    max_val: i32,
) {
    for y in 0..h {
        let d = &mut to[y * stride..y * stride + W];
        let s = &other[y * other_stride..y * other_stride + W];
        for x in 0..W {
            let v = ((d[x].get() * w0 + s[x].get() * w1 + bias) >> shift).clamp(0, max_val);
            d[x] = S::put(v);
        }
    }
}

/// Clause 8.4.2.3.2, two predictions; `to` holds that of list 0 and gets the result, `other` is that
/// of list 1. `weights` are -128..=128, `offsets` as sent in the slice header, `log` 0..=7.
pub fn weight_two<S: Sample>(
    to: &mut [S],
    stride: usize,
    other: &[S],
    other_stride: usize,
    size: [usize; 2],
    log: u32,
    weights: [i32; 2],
    offsets: [i32; 2],
    depth: u32,
) {
    let [w, h] = size;
    let max_val = max_sample_value(depth);
    let depth_shift = depth.saturating_sub(8).min(8);

    if (-1024..=1024).contains(&weights[0])
        && (-1024..=1024).contains(&weights[1])
        && (-1024..=1024).contains(&offsets[0])
        && (-1024..=1024).contains(&offsets[1])
        && log <= 7
    {
        let o0 = offsets[0] << depth_shift;
        let o1 = offsets[1] << depth_shift;
        let off = (o0 + o1 + 1) >> 1;
        let shift = log + 1;
        let bias = (1i32 << log) + (off << shift);
        let w0 = weights[0];
        let w1 = weights[1];
        match w {
            16 => weight_two_fast_w::<S, 16>(to, stride, other, other_stride, h, w0, w1, bias, shift, max_val),
            8 => weight_two_fast_w::<S, 8>(to, stride, other, other_stride, h, w0, w1, bias, shift, max_val),
            4 => weight_two_fast_w::<S, 4>(to, stride, other, other_stride, h, w0, w1, bias, shift, max_val),
            2 => weight_two_fast_w::<S, 2>(to, stride, other, other_stride, h, w0, w1, bias, shift, max_val),
            _ => {
                for y in 0..h {
                    let dst_row = &mut to[y * stride..y * stride + w];
                    let src_row = &other[y * other_stride..y * other_stride + w];
                    for x in 0..w {
                        let v = ((dst_row[x].get() * w0 + src_row[x].get() * w1 + bias) >> shift)
                            .clamp(0, max_val);
                        dst_row[x] = S::put(v);
                    }
                }
            }
        }
    } else {
        let o0 = i128::from(offsets[0]) << depth_shift;
        let o1 = i128::from(offsets[1]) << depth_shift;
        let off = (o0 + o1 + 1) >> 1;
        let w0 = i128::from(weights[0]);
        let w1 = i128::from(weights[1]);
        let max128 = i128::from(max_val);
        for y in 0..h {
            let dst_row = &mut to[y * stride..y * stride + w];
            let src_row = &other[y * other_stride..y * other_stride + w];
            for x in 0..w {
                let prod = i128::from(dst_row[x].get()) * w0 + i128::from(src_row[x].get()) * w1;
                let weighted = if log >= 64 {
                    0
                } else {
                    (prod + (1i128 << log)) >> (log + 1)
                };
                let v = (weighted + off).clamp(0, max128) as i32;
                dst_row[x] = S::put(v);
            }
        }
    }
}

/// The weights for list 0 and 1 of the implicit mode (clause 8.4.3, referencing 8.4.1.2.3; used
/// with logWD 5 and offsets 0), from the picture order counts of the current picture and of the
/// two references. `long`: one of the two is a long-term reference. Any `i32` order count can come
/// from a damaged stream.
pub fn implicit_weights(current: i32, order: [i32; 2], long: bool) -> [i32; 2] {
    let diff_10 = i64::from(order[1]) - i64::from(order[0]);
    if long || diff_10 == 0 {
        return [32, 32];
    }
    let diff_c0 = i64::from(current) - i64::from(order[0]);
    let tb = diff_c0.clamp(-128, 127) as i32;
    let td = diff_10.clamp(-128, 127) as i32;
    let tx = (16384 + (td / 2).abs()) / td;
    let dist_scale_factor = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
    let w1 = dist_scale_factor >> 2;
    if !(-64..=128).contains(&w1) {
        [32, 32]
    } else {
        [64 - w1, w1]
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
    // Separate literal transcription of ITU-T Rec. H.264 (08/2021) formulas
    // -------------------------------------------------------------------------

    fn ref_clip3(x: i32, y: i32, z: i32) -> i32 {
        if z < x {
            x
        } else if z > y {
            y
        } else {
            z
        }
    }

    fn ref_clip3_i64(x: i64, y: i64, z: i64) -> i64 {
        if z < x {
            x
        } else if z > y {
            y
        } else {
            z
        }
    }

    fn ref_clip1(v: i32, depth: u32) -> i32 {
        ref_clip3(0, (1i32 << depth) - 1, v)
    }

    /// Literal Equation (8-239) & (8-240): single clipped sample lookup.
    fn ref_plane_get<S: Sample>(plane: &Plane<S>, x: i64, y: i64) -> i32 {
        let cx = ref_clip3_i64(0, plane.width as i64 - 1, x) as usize;
        let cy = ref_clip3_i64(0, plane.height as i64 - 1, y) as usize;
        assert!(cx < plane.width && cy < plane.height);
        plane.data[cy * plane.stride + cx].get()
    }

    /// Literal Clause 8.4.2.2.1 (Table 8-11, Equations 8-239..8-261, Table 8-12) for one sample.
    fn ref_luma_sample<S: Sample>(
        from: &Plane<S>,
        x_int: i64,
        y_int: i64,
        x_frac: i32,
        y_frac: i32,
        depth: u32,
    ) -> i32 {
        let s = |dx: i64, dy: i64| ref_plane_get(from, x_int + dx, y_int + dy);

        // Table 8-11 named samples A..U
        let a_s = s(0, -2);
        let b_s = s(1, -2);
        let c_s = s(0, -1);
        let d_s = s(1, -1);
        let e_s = s(-2, 0);
        let f_s = s(-1, 0);
        let g_s = s(0, 0);
        let h_s = s(1, 0);
        let i_s = s(2, 0);
        let j_s = s(3, 0);
        let k_s = s(-2, 1);
        let l_s = s(-1, 1);
        let m_s = s(0, 1);
        let n_s = s(1, 1);
        let p_s = s(2, 1);
        let q_s = s(3, 1);
        let r_s = s(0, 2);
        let s_s = s(1, 2);
        let t_s = s(0, 3);
        let u_s = s(1, 3);

        // Horizontal 6-taps for aa, bb, b1, s1, gg, hh (Figure 8-4 & Eq. 8-241)
        let h6 = |dy: i64| {
            s(-2, dy) - 5 * s(-1, dy) + 20 * s(0, dy) + 20 * s(1, dy) - 5 * s(2, dy) + s(3, dy)
        };
        let aa = h6(-2);
        let bb = h6(-1);
        let b1 = e_s - 5 * f_s + 20 * g_s + 20 * h_s - 5 * i_s + j_s; // (8-241)
        let s1 = k_s - 5 * l_s + 20 * m_s + 20 * n_s - 5 * p_s + q_s;
        let gg = h6(2);
        let hh = h6(3);

        // Vertical 6-taps for h1, m1 (Eq. 8-242)
        let h1 = a_s - 5 * c_s + 20 * g_s + 20 * m_s - 5 * r_s + t_s; // (8-242)
        let m1 = b_s - 5 * d_s + 20 * h_s + 20 * n_s - 5 * s_s + u_s;

        // Half-pel clipped values (Eq. 8-243, 8-244, 8-248, 8-249)
        let b = ref_clip1((b1 + 16) >> 5, depth);
        let h = ref_clip1((h1 + 16) >> 5, depth);
        let s_half = ref_clip1((s1 + 16) >> 5, depth);
        let m = ref_clip1((m1 + 16) >> 5, depth);

        // Center half-pel j (Eq. 8-246, 8-247)
        let j1 = aa - 5 * bb + 20 * b1 + 20 * s1 - 5 * gg + hh;
        let j = ref_clip1((j1 + 512) >> 10, depth);

        // Quarter-pel averages (Eq. 8-250..8-261) & Table 8-12
        match (x_frac, y_frac) {
            (0, 0) => g_s,
            (1, 0) => (g_s + b + 1) >> 1,      // a (8-250)
            (2, 0) => b,                        // b (8-243)
            (3, 0) => (h_s + b + 1) >> 1,      // c (8-251)
            (0, 1) => (g_s + h + 1) >> 1,      // d (8-252)
            (1, 1) => (b + h + 1) >> 1,        // e (8-258)
            (2, 1) => (b + j + 1) >> 1,        // f (8-254)
            (3, 1) => (b + m + 1) >> 1,        // g (8-259)
            (0, 2) => h,                        // h (8-244)
            (1, 2) => (h + j + 1) >> 1,        // i (8-255)
            (2, 2) => j,                        // j (8-247)
            (3, 2) => (j + m + 1) >> 1,        // k (8-256)
            (0, 3) => (m_s + h + 1) >> 1,      // n (8-253)
            (1, 3) => (h + s_half + 1) >> 1,   // p (8-260)
            (2, 3) => (j + s_half + 1) >> 1,   // q (8-257)
            (3, 3) => (m + s_half + 1) >> 1,   // r (8-261)
            _ => unreachable!(),
        }
    }

    /// Literal Clause 8.4.2.2.2 (Equations 8-262..8-270) for one chroma sample.
    fn ref_chroma_sample<S: Sample>(
        from: &Plane<S>,
        x_int: i64,
        y_int: i64,
        x_frac: i32,
        y_frac: i32,
    ) -> i32 {
        let a = ref_plane_get(from, x_int, y_int);
        let b = ref_plane_get(from, x_int + 1, y_int);
        let c = ref_plane_get(from, x_int, y_int + 1);
        let d = ref_plane_get(from, x_int + 1, y_int + 1);
        ((8 - x_frac) * (8 - y_frac) * a
            + x_frac * (8 - y_frac) * b
            + (8 - x_frac) * y_frac * c
            + x_frac * y_frac * d
            + 32)
            >> 6
    }

    /// Literal Clause 8.4.2.3.1 (Eq. 8-273).
    fn ref_average_sample(p0: i32, p1: i32) -> i32 {
        (p0 + p1 + 1) >> 1
    }

    /// Literal Clause 8.4.2.3.2 (Eq. 8-274/8-275) + Clause 8.4.3 (Eq. 8-291/8-296).
    fn ref_weight_one_sample(p: i32, log_wd: u32, w: i32, off_hdr: i32, depth: u32) -> i32 {
        let o = off_hdr * (1i32 << (depth - 8));
        let raw = if log_wd >= 1 {
            ((p * w + (1i32 << (log_wd - 1))) >> log_wd) + o
        } else {
            p * w + o
        };
        ref_clip1(raw, depth)
    }

    /// Literal Clause 8.4.2.3.2 (Eq. 8-276) + Clause 8.4.3 (Eq. 8-291/8-292/8-296/8-297).
    fn ref_weight_two_sample(
        p0: i32,
        p1: i32,
        log_wd: u32,
        w0: i32,
        w1: i32,
        o0_hdr: i32,
        o1_hdr: i32,
        depth: u32,
    ) -> i32 {
        let o0 = o0_hdr * (1i32 << (depth - 8));
        let o1 = o1_hdr * (1i32 << (depth - 8));
        let raw = ((p0 * w0 + p1 * w1 + (1i32 << log_wd)) >> (log_wd + 1)) + ((o0 + o1 + 1) >> 1);
        ref_clip1(raw, depth)
    }

    /// Literal Clause 8.4.3 item 2 (Eq. 8-280..8-283) & Clause 8.4.1.2.3 (Eq. 8-197, 8-198, 8-201, 8-202).
    fn ref_implicit_weights(cur: i32, poc0: i32, poc1: i32, long_term: bool) -> [i32; 2] {
        let diff_10 = i64::from(poc1) - i64::from(poc0);
        if long_term || diff_10 == 0 {
            return [32, 32];
        }
        let tb = ref_clip3_i64(-128, 127, i64::from(cur) - i64::from(poc0)) as i32;
        let td = ref_clip3_i64(-128, 127, diff_10) as i32;
        let tx = (16384 + (td / 2).abs()) / td;
        let dist_scale_factor = ref_clip3(-1024, 1023, (tb * tx + 32) >> 6);
        let dsf_div4 = dist_scale_factor >> 2;
        if dsf_div4 < -64 || dsf_div4 > 128 {
            [32, 32]
        } else {
            [64 - dsf_div4, dsf_div4]
        }
    }

    /// Make a reference plane with `stride > width`, poisoning the margin columns `width..stride`
    /// with values that would immediately corrupt results if ever read.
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
                // Mix random values with frequent 0 and max_val to exercise filter clipping edges.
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

    /// Build a destination buffer with guard rows before/after and guard columns after each row.
    fn make_guarded_dst<S: Sample>(
        rng: &mut Rng,
        _w: usize,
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

    fn assert_guards_untouched<S: Sample + PartialEq + std::fmt::Debug>(
        buf: &[S],
        orig: &[S],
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

    fn verify_luma_for_depth<S: Sample + PartialEq + std::fmt::Debug>(
        depth: u32,
        seed: u64,
        poison: S,
    ) -> usize {
        let mut rng = Rng::new(seed);
        let max_val = (1i32 << depth) - 1;
        let width = 48usize;
        let height = 32usize;
        let (data, plane_stride) = make_plane(&mut rng, width, height, 13, max_val, poison);
        let plane = Plane {
            data: &data,
            stride: plane_stride,
            width,
            height,
        };

        let sizes = [
            [4, 4],
            [4, 8],
            [4, 16],
            [8, 4],
            [8, 8],
            [8, 16],
            [16, 4],
            [16, 8],
            [16, 16],
        ];
        // Integer anchor coordinates covering interior, all 4 edges, all 4 corners, partially
        // outside, and far outside on all sides (up to +-2^20 quarter-pels = +-2^18 full-pels).
        let base_coords: &[(i32, i32)] = &[
            (12, 8),           // strictly interior
            (0, 0),            // top-left corner
            (48 - 16, 0),      // top-right edge
            (0, 32 - 16),      // bottom-left edge
            (48 - 4, 32 - 4),  // bottom-right corner
            (-2, -2),          // top-left partially outside
            (46, -1),          // top-right partially outside
            (-3, 30),          // bottom-left partially outside
            (45, 29),          // bottom-right partially outside
            (20, -10),         // outside top
            (20, 40),          // outside bottom
            (-12, 10),         // outside left
            (60, 10),          // outside right
            (-262_144, 10),    // far outside left (-2^20 qpel)
            (262_140, 10),     // far outside right (+2^20 qpel)
            (10, -262_144),    // far outside top
            (10, 262_140),     // far outside bottom
            (-262_144, -262_144),
            (262_140, 262_140),
        ];

        let mut cases = 0usize;
        for &size in &sizes {
            let [w, h] = size;
            for y_frac in 0..4 {
                for x_frac in 0..4 {
                    // Pick 4 deterministic positions per (size, frac) plus a random edge/interior one.
                    let idx_base = (y_frac * 4 + x_frac) as usize;
                    let mut coords = [
                        base_coords[idx_base % base_coords.len()],
                        base_coords[(idx_base + 5) % base_coords.len()],
                        base_coords[(idx_base + 11) % base_coords.len()],
                        (rng.range_i32(-20, width as i32 + 20), rng.range_i32(-20, height as i32 + 20)),
                    ];
                    // Ensure interior is always tested for every (size, frac).
                    coords[0] = (12, 8);
                    for (ix, iy) in coords {
                        let at = [ix * 4 + x_frac, iy * 4 + y_frac];
                        let dst_stride = w + rng.range_usize(0, 11);
                        let prefix = rng.range_usize(1, 9);
                        let suffix = rng.range_usize(1, 9);
                        let (mut buf, orig) =
                            make_guarded_dst(&mut rng, w, h, dst_stride, prefix, suffix, max_val);

                        luma(&plane, at, size, depth, &mut buf[prefix..], dst_stride);

                        assert_guards_untouched(&buf, &orig, prefix, dst_stride, w, h);

                        let x_int = i64::from(at[0] >> 2);
                        let y_int = i64::from(at[1] >> 2);
                        let xf = at[0] & 3;
                        let yf = at[1] & 3;
                        for y in 0..h {
                            for x in 0..w {
                                let want = ref_luma_sample(
                                    &plane,
                                    x_int + x as i64,
                                    y_int + y as i64,
                                    xf,
                                    yf,
                                    depth,
                                );
                                let got = buf[prefix + y * dst_stride + x].get();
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
        cases
    }

    fn verify_chroma_for_depth<S: Sample + PartialEq + std::fmt::Debug>(
        depth: u32,
        seed: u64,
        poison: S,
    ) -> usize {
        let mut rng = Rng::new(seed);
        let max_val = (1i32 << depth) - 1;
        let width = 24usize;
        let height = 16usize;
        let (data, plane_stride) = make_plane(&mut rng, width, height, 9, max_val, poison);
        let plane = Plane {
            data: &data,
            stride: plane_stride,
            width,
            height,
        };

        let sizes = [
            [2, 2],
            [2, 4],
            [2, 8],
            [4, 2],
            [4, 4],
            [4, 8],
            [8, 2],
            [8, 4],
            [8, 8],
        ];
        let base_coords: &[(i32, i32)] = &[
            (6, 4),
            (0, 0),
            (23, 0),
            (0, 15),
            (23, 15),
            (-1, -1),
            (22, -2),
            (-2, 14),
            (20, 13),
            (-131_072, 4),
            (131_070, 4),
            (4, -131_072),
            (4, 131_070),
        ];

        let mut cases = 0usize;
        for &size in &sizes {
            let [w, h] = size;
            for y_frac in 0..8 {
                for x_frac in 0..8 {
                    let idx_base = (y_frac * 8 + x_frac) as usize;
                    let coords = [
                        (6, 4),
                        base_coords[idx_base % base_coords.len()],
                        (
                            rng.range_i32(-12, width as i32 + 12),
                            rng.range_i32(-12, height as i32 + 12),
                        ),
                    ];
                    for (ix, iy) in coords {
                        let at = [ix * 8 + x_frac, iy * 8 + y_frac];
                        let dst_stride = w + rng.range_usize(0, 7);
                        let prefix = rng.range_usize(1, 5);
                        let suffix = rng.range_usize(1, 5);
                        let (mut buf, orig) =
                            make_guarded_dst(&mut rng, w, h, dst_stride, prefix, suffix, max_val);

                        chroma(&plane, at, size, &mut buf[prefix..], dst_stride);

                        assert_guards_untouched(&buf, &orig, prefix, dst_stride, w, h);

                        let x_int = i64::from(at[0] >> 3);
                        let y_int = i64::from(at[1] >> 3);
                        let xf = at[0] & 7;
                        let yf = at[1] & 7;
                        for y in 0..h {
                            for x in 0..w {
                                let want = ref_chroma_sample(
                                    &plane,
                                    x_int + x as i64,
                                    y_int + y as i64,
                                    xf,
                                    yf,
                                );
                                let got = buf[prefix + y * dst_stride + x].get();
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
        cases
    }

    #[test]
    fn luma_all_16_positions_8bit_and_10bit() {
        let c8 = verify_luma_for_depth::<u8>(8, 0x1111_2222_3333_4444, 0xA5u8);
        let c10 = verify_luma_for_depth::<u16>(10, 0x5555_6666_7777_8888, 0x03FFu16);
        assert_eq!(c8, 9 * 16 * 4);
        assert_eq!(c10, 9 * 16 * 4);
    }

    #[test]
    fn chroma_all_64_positions_8bit_and_10bit() {
        let c8 = verify_chroma_for_depth::<u8>(8, 0xAAAA_BBBB_CCCC_DDDD, 0x5Au8);
        let c10 = verify_chroma_for_depth::<u16>(10, 0x1234_5678_9ABC_DEF0, 0x03FEu16);
        assert_eq!(c8, 9 * 64 * 3);
        assert_eq!(c10, 9 * 64 * 3);
    }

    #[test]
    fn average_all_sizes_8bit_and_10bit() {
        fn run<S: Sample + PartialEq + std::fmt::Debug>(depth: u32, seed: u64) {
            let mut rng = Rng::new(seed);
            let max_val = (1i32 << depth) - 1;
            let dims = [2usize, 4, 8, 16];
            for &w in &dims {
                for &h in &dims {
                    let stride0 = w + rng.range_usize(0, 9);
                    let stride1 = w + rng.range_usize(0, 9);
                    let prefix = rng.range_usize(1, 7);
                    let suffix = rng.range_usize(1, 7);
                    let (mut dst, orig) =
                        make_guarded_dst::<S>(&mut rng, w, h, stride0, prefix, suffix, max_val);
                    let (other, _) = make_guarded_dst::<S>(&mut rng, w, h, stride1, 0, 3, max_val);

                    average(&mut dst[prefix..], stride0, &other, stride1, [w, h]);
                    assert_guards_untouched(&dst, &orig, prefix, stride0, w, h);

                    for y in 0..h {
                        for x in 0..w {
                            let p0 = orig[prefix + y * stride0 + x].get();
                            let p1 = other[y * stride1 + x].get();
                            let want = ref_average_sample(p0, p1);
                            let got = dst[prefix + y * stride0 + x].get();
                            assert_eq!(got, want, "average mismatch depth={depth} {w}x{h} ({x},{y})");
                        }
                    }
                }
            }
        }
        run::<u8>(8, 0x0102_0304_0506_0708);
        run::<u16>(10, 0x0807_0605_0403_0201);
    }

    #[test]
    fn weight_one_and_two_against_formulas() {
        fn run<S: Sample + PartialEq + std::fmt::Debug>(depth: u32, seed: u64) {
            let mut rng = Rng::new(seed);
            let max_val = (1i32 << depth) - 1;
            let dims = [2usize, 4, 8, 16];
            let edge_weights = [-128i32, -127, -64, -1, 0, 1, 32, 64, 127, 128];
            let edge_offsets = [-128i32, -127, -1, 0, 1, 127];

            // Test weight_one across all logWD (0..=7), edge weights/offsets, and all sizes.
            for log in 0..=7u32 {
                for &wgt in &edge_weights {
                    for &off in &edge_offsets {
                        let w = dims[rng.range_usize(0, 3)];
                        let h = dims[rng.range_usize(0, 3)];
                        let stride = w + rng.range_usize(0, 7);
                        let prefix = 3;
                        let suffix = 5;
                        let (mut dst, orig) =
                            make_guarded_dst::<S>(&mut rng, w, h, stride, prefix, suffix, max_val);
                        // Force 0 and max_val into the first two positions of the block.
                        dst[prefix] = S::put(0);
                        dst[prefix + 1] = S::put(max_val);
                        let mut orig_block = orig.clone();
                        orig_block[prefix] = S::put(0);
                        orig_block[prefix + 1] = S::put(max_val);

                        weight_one(&mut dst[prefix..], stride, [w, h], log, wgt, off, depth);
                        assert_guards_untouched(&dst, &orig_block, prefix, stride, w, h);

                        for y in 0..h {
                            for x in 0..w {
                                let p = orig_block[prefix + y * stride + x].get();
                                let want = ref_weight_one_sample(p, log, wgt, off, depth);
                                let got = dst[prefix + y * stride + x].get();
                                assert_eq!(
                                    got, want,
                                    "weight_one mismatch depth={depth} log={log} w={wgt} o={off} p={p}"
                                );
                            }
                        }
                    }
                }
            }

            // Test weight_two across all logWD (0..=7), extreme weights/offsets, odd offset sums,
            // and all block sizes.
            for &w in &dims {
                for &h in &dims {
                    for log in 0..=7u32 {
                        let pairs = [
                            ([-128, -128], [-128, -128]),
                            ([128, 128], [127, 127]),
                            ([128, -128], [1, 0]),   // odd offset sum: tests 10-bit shift-before-avg
                            ([-64, 128], [-1, 0]),   // negative odd offset sum
                            ([32, 32], [0, 0]),      // implicit default
                            ([0, 0], [-128, 127]),
                            (
                                [rng.range_i32(-128, 128), rng.range_i32(-128, 128)],
                                [rng.range_i32(-128, 127), rng.range_i32(-128, 127)],
                            ),
                        ];
                        for (weights, offsets) in pairs {
                            let stride0 = w + rng.range_usize(0, 7);
                            let stride1 = w + rng.range_usize(0, 7);
                            let prefix = 4;
                            let suffix = 4;
                            let (mut dst, mut orig) = make_guarded_dst::<S>(
                                &mut rng, w, h, stride0, prefix, suffix, max_val,
                            );
                            let (mut other, _) =
                                make_guarded_dst::<S>(&mut rng, w, h, stride1, 0, 2, max_val);
                            dst[prefix] = S::put(0);
                            orig[prefix] = S::put(0);
                            other[0] = S::put(max_val);
                            dst[prefix + 1] = S::put(max_val);
                            orig[prefix + 1] = S::put(max_val);
                            other[1] = S::put(max_val);

                            weight_two(
                                &mut dst[prefix..],
                                stride0,
                                &other,
                                stride1,
                                [w, h],
                                log,
                                weights,
                                offsets,
                                depth,
                            );
                            assert_guards_untouched(&dst, &orig, prefix, stride0, w, h);

                            for y in 0..h {
                                for x in 0..w {
                                    let p0 = orig[prefix + y * stride0 + x].get();
                                    let p1 = other[y * stride1 + x].get();
                                    let want = ref_weight_two_sample(
                                        p0, p1, log, weights[0], weights[1], offsets[0],
                                        offsets[1], depth,
                                    );
                                    let got = dst[prefix + y * stride0 + x].get();
                                    assert_eq!(
                                        got, want,
                                        "weight_two mismatch depth={depth} log={log} w={weights:?} o={offsets:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        run::<u8>(8, 0xCAFE_BABE_1234_5678);
        run::<u16>(10, 0xDEAD_BEEF_8765_4321);
    }

    #[test]
    fn implicit_weights_against_clause_8_4_3() {
        let mut rng = Rng::new(0x0F0E_0D0C_0B0A_0908);

        // Long-term or equal order counts always yield [32, 32].
        assert_eq!(implicit_weights(5, [0, 10], true), [32, 32]);
        assert_eq!(implicit_weights(5, [7, 7], false), [32, 32]);

        // Exact boundary checks around w1 = -64 and w1 = 128.
        // td = 2, tb = -2 => tx = 8192, dsf = (-16384 + 32) >> 6 = -256 => w1 = -64 => [128, -64]
        assert_eq!(implicit_weights(-2, [0, 2], false), [128, -64]);
        // td = 2, tb = -3 => dsf = -384 => w1 = -96 (< -64) => [32, 32]
        assert_eq!(implicit_weights(-3, [0, 2], false), [32, 32]);
        // td = 2, tb = 4 => dsf = 512 => w1 = 128 => [-64, 128]
        assert_eq!(implicit_weights(4, [0, 2], false), [-64, 128]);
        // td = 2, tb = 5 => dsf = 640 => w1 = 160 (> 128) => [32, 32]
        assert_eq!(implicit_weights(5, [0, 2], false), [32, 32]);

        // Dense grid covering negative/positive td and tb including clipping at -128/127.
        let vals = [-200, -129, -128, -127, -64, -5, -3, -2, -1, 0, 1, 2, 3, 5, 64, 127, 128, 200];
        for &cur in &vals {
            for &p0 in &vals {
                for &p1 in &vals {
                    for &long in &[false, true] {
                        let got = implicit_weights(cur, [p0, p1], long);
                        let want = ref_implicit_weights(cur, p0, p1, long);
                        assert_eq!(got, want, "cur={cur} order=[{p0},{p1}] long={long}");
                        assert!((-64..=128).contains(&got[0]));
                        assert!((-64..=128).contains(&got[1]));
                        assert_eq!(got[0] + got[1], 64);
                    }
                }
            }
        }

        // Random POC triples across full i32 range.
        for _ in 0..2000 {
            let cur = rng.range_i32(i32::MIN, i32::MAX);
            let p0 = rng.range_i32(i32::MIN, i32::MAX);
            let p1 = rng.range_i32(i32::MIN, i32::MAX);
            let long = (rng.next_u64() & 7) == 0;
            assert_eq!(
                implicit_weights(cur, [p0, p1], long),
                ref_implicit_weights(cur, p0, p1, long)
            );
        }
    }

    #[test]
    fn damaged_stream_extremes_no_panic_or_overflow() {
        // Extreme vectors for luma and chroma (full i32 extremes, including odd fractions).
        let data8 = vec![255u8; 32 * 32];
        let plane8 = Plane {
            data: &data8,
            stride: 32,
            width: 16,
            height: 16,
        };
        let data16 = vec![u16::MAX; 32 * 32];
        let plane16 = Plane {
            data: &data16,
            stride: 32,
            width: 16,
            height: 16,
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
        let mut dst8 = vec![0u8; 16 * 16];
        let mut dst16 = vec![0u16; 16 * 16];
        for &ax in &extreme_coords {
            for &ay in &extreme_coords {
                luma(&plane8, [ax, ay], [16, 16], 8, &mut dst8, 16);
                luma(&plane16, [ax, ay], [16, 16], 10, &mut dst16, 16);
                chroma(&plane8, [ax, ay], [8, 8], &mut dst8, 8);
                chroma(&plane16, [ax, ay], [8, 8], &mut dst16, 8);
            }
        }

        // Extreme order counts for implicit_weights.
        let extreme_pocs = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for &cur in &extreme_pocs {
            for &p0 in &extreme_pocs {
                for &p1 in &extreme_pocs {
                    let w = implicit_weights(cur, [p0, p1], false);
                    assert_eq!(w[0] + w[1], 64);
                }
            }
        }

        // Extreme weights, offsets, and logWD for weight_one and weight_two.
        let extreme_vals = [i32::MIN, -1_000_000, -128, 0, 128, 1_000_000, i32::MAX];
        let extreme_logs = [0u32, 1, 7, 8, 31, 32, 63, 64, 127, u32::MAX];
        let other16 = vec![u16::MAX; 16 * 16];
        for &log in &extreme_logs {
            for &w0 in &extreme_vals {
                for &o0 in &extreme_vals {
                    let mut b16 = vec![u16::MAX; 16 * 16];
                    weight_one(&mut b16, 16, [4, 4], log, w0, o0, 10);
                    assert!(b16[0] <= 1023);
                    weight_two(&mut b16, 16, &other16, 16, [4, 4], log, [w0, w0], [o0, o0], 10);
                    assert!(b16[0] <= 1023);
                }
            }
        }
    }

    #[test]
    fn clip_coord_invariant_bounds() {
        for len in [1usize, 8, 16, 1920, 4096] {
            for c in [i64::MIN, -1_000_000, -1, 0, 1, len as i64 - 1, len as i64, 1_000_000, i64::MAX]
            {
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
    fn bench_luma_16x16_positions() {
        let mut rng = Rng::new(0xBEEF_CAFE_0000_0001);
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

        let iters = 200_000usize;
        let cases: &[(&str, [i32; 2])] = &[
            ("whole (0,0)", [0, 0]),
            ("half-h (2,0)", [2, 0]),
            ("half-v (0,2)", [0, 2]),
            ("half-hv (2,2)", [2, 2]),
            ("diag (1,1)", [1, 1]),
            ("diag (3,3)", [3, 3]),
            ("qpel-hv (1,2)", [1, 2]),
            ("qpel-vh (2,1)", [2, 1]),
        ];

        let mut dst8 = [0u8; 16 * 16];
        let mut dst16 = [0u16; 16 * 16];

        println!("--- 8-bit luma 16x16 ({iters} iters, interior) ---");
        for &(name, frac) in cases {
            let t0 = Instant::now();
            for i in 0..iters {
                let x = ((i * 17) % (width - 32) + 8) as i32;
                let y = ((i * 13) % (height - 32) + 8) as i32;
                let at = [x * 4 + frac[0], y * 4 + frac[1]];
                luma(
                    black_box(&plane8),
                    black_box(at),
                    [16, 16],
                    8,
                    black_box(&mut dst8),
                    16,
                );
            }
            let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            println!("  {name:16}: {ns:7.1} ns/block");
        }

        println!("--- 10-bit luma 16x16 ({iters} iters, interior) ---");
        for &(name, frac) in cases {
            let t0 = Instant::now();
            for i in 0..iters {
                let x = ((i * 17) % (width - 32) + 8) as i32;
                let y = ((i * 13) % (height - 32) + 8) as i32;
                let at = [x * 4 + frac[0], y * 4 + frac[1]];
                luma(
                    black_box(&plane16),
                    black_box(at),
                    [16, 16],
                    10,
                    black_box(&mut dst16),
                    16,
                );
            }
            let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            println!("  {name:16}: {ns:7.1} ns/block");
        }
    }
}
