//! Scaling and inverse transforms of coefficients (ITU-T H.264, clauses 8.5.9 to 8.5.13).

use super::h264_reader::ZIGZAG_4X4;
use super::Sample;
use crate::media::native::h264::Scaling;
use crate::media::native::jpeg::ZIGZAG_8X8;

/// Factors of the 4x4 transform for each QP modulo 6: at even places, at odd ones, elsewhere.
const NORM_4X4: [[i32; 3]; 6] = [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]];
/// The same for the 8x8 transform and its six kinds of places.
const NORM_8X8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// What each coefficient is multiplied with, for every QP from the lowest of the bit depth on.
pub(super) struct Scale {
    /// Six lists: intra luma, Cb and Cr, then inter.
    small: [Vec<[i32; 16]>; 6],
    /// Intra and inter luma.
    large: [Vec<[i32; 64]>; 2],
}

impl Scale {
    pub fn new(s: &Scaling, depth: u32) -> Self {
        let count = 52 + 6 * (depth as usize - 8);
        let small = s.small.each_ref().map(|list| {
            (0..count).map(|qp| {
                let mut t = [0; 16];
                for (&at, &w) in ZIGZAG_4X4.iter().zip(list) {
                    let at = usize::from(at);
                    let kind = match (at / 4 % 2, at % 2) {
                        (0, 0) => 0,
                        (1, 1) => 1,
                        _ => 2,
                    };
                    t[at] = i32::from(w) * NORM_4X4[qp % 6][kind] << (qp / 6);
                }
                t
            })
            .collect()
        });
        let large = s.large.each_ref().map(|list| {
            (0..count).map(|qp| {
                let mut t = [0; 64];
                for (&at, &w) in ZIGZAG_8X8.iter().zip(list) {
                    let at = usize::from(at);
                    let kind = match (at / 8 % 4, at % 4) {
                        (0, 0) => 0,
                        (1 | 3, 1 | 3) => 1,
                        (2, 2) => 2,
                        (0, 1 | 3) | (1 | 3, 0) => 3,
                        (0, 2) | (2, 0) => 4,
                        _ => 5,
                    };
                    t[at] = i32::from(w) * NORM_8X8[qp % 6][kind] << (qp / 6);
                }
                t
            })
            .collect()
        });
        Self { small, large }
    }

    /// `plane`: 0 luma, 1 Cb, 2 Cr. `qp` counts from the lowest one of the bit depth.
    pub fn small(&self, intra: bool, plane: usize, qp: usize) -> &[i32; 16] {
        &self.small[plane + if intra { 0 } else { 3 }][qp]
    }

    pub fn large(&self, intra: bool, qp: usize) -> &[i32; 64] {
        &self.large[usize::from(!intra)][qp]
    }
}

/// The 16 DC values of a macroblock with one intra mode, scaled (clause 8.5.10).
pub(super) fn luma_dc(c: &[i32; 16], scale: i32) -> [i32; 16] {
    let mut t = *c;
    let turn = |t: &mut [i32; 16], at: usize, step: usize| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| t[at + i * step]);
        let (p, q, r, s) = (a + b, a - b, c + d, c - d);
        for (i, v) in [p + r, p - r, q - s, q + s].into_iter().enumerate() {
            t[at + i * step] = v;
        }
    };
    (0..4).for_each(|i| turn(&mut t, 4 * i, 1));
    (0..4).for_each(|i| turn(&mut t, i, 4));
    t.map(|v| v.wrapping_mul(scale).wrapping_add(32) >> 6)
}

/// The 4 DC values of a chroma plane, scaled (clause 8.5.11).
pub(super) fn chroma_dc(c: &[i32; 4], scale: i32) -> [i32; 4] {
    let [a, b, c, d] = *c;
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d].map(|v| v.wrapping_mul(scale) >> 5)
}

/// Adds a transformed block to the picture. Damaged streams can hold values that no encoder makes;
/// their sums may wrap.
fn add<S: Sample, const N: usize>(r: &[i32], p: &mut [S], stride: usize, depth: u32) {
    let max = (1 << depth) - 1;
    for (row, r) in p.chunks_mut(stride).zip(r.chunks_exact(N)) {
        for (s, &r) in row[..N].iter_mut().zip(r) {
            *s = S::put((s.get() + (r.wrapping_add(32) >> 6)).clamp(0, max));
        }
    }
}

/// Clause 8.5.12. `dc` replaces the first coefficient. Leaves `c` at zero.
pub(super) fn small<S: Sample>(c: &mut [i32; 16], scale: &[i32; 16], dc: Option<i32>, p: &mut [S], stride: usize, depth: u32) {
    let mut d: [i32; 16] = std::array::from_fn(|i| c[i].wrapping_mul(scale[i]).wrapping_add(8) >> 4);
    *c = [0; 16];
    if let Some(dc) = dc {
        d[0] = dc;
    }
    let turn = |[a, b, c, d]: [i32; 4]| {
        let (e, f) = (a.wrapping_add(c), a.wrapping_sub(c));
        let (g, h) = ((b >> 1).wrapping_sub(d), b.wrapping_add(d >> 1));
        [e.wrapping_add(h), f.wrapping_add(g), f.wrapping_sub(g), e.wrapping_sub(h)]
    };
    for row in d.chunks_exact_mut(4) {
        row.copy_from_slice(&turn([row[0], row[1], row[2], row[3]]));
    }
    for i in 0..4 {
        let t = turn([d[i], d[i + 4], d[i + 8], d[i + 12]]);
        (d[i], d[i + 4], d[i + 8], d[i + 12]) = (t[0], t[1], t[2], t[3]);
    }
    add::<S, 4>(&d, p, stride, depth);
}

/// Clause 8.5.13. Leaves `c` at zero.
pub(super) fn large<S: Sample>(c: &mut [i32; 64], scale: &[i32; 64], p: &mut [S], stride: usize, depth: u32) {
    let mut d: [i32; 64] = std::array::from_fn(|i| c[i].wrapping_mul(scale[i]).wrapping_add(32) >> 6);
    *c = [0; 64];
    let turn = |d: [i32; 8]| {
        use std::num::Wrapping as W;
        let d = d.map(W);
        let e = [
            d[0] + d[4],
            d[5] - d[3] - d[7] - (d[7] >> 1),
            d[0] - d[4],
            d[1] + d[7] - d[3] - (d[3] >> 1),
            (d[2] >> 1) - d[6],
            d[7] - d[1] + d[5] + (d[5] >> 1),
            d[2] + (d[6] >> 1),
            d[3] + d[5] + d[1] + (d[1] >> 1),
        ];
        let f = [
            e[0] + e[6],
            e[1] + (e[7] >> 2),
            e[2] + e[4],
            e[3] + (e[5] >> 2),
            e[2] - e[4],
            (e[3] >> 2) - e[5],
            e[0] - e[6],
            e[7] - (e[1] >> 2),
        ];
        [f[0] + f[7], f[2] + f[5], f[4] + f[3], f[6] + f[1], f[6] - f[1], f[4] - f[3], f[2] - f[5], f[0] - f[7]].map(|v| v.0)
    };
    for row in d.chunks_exact_mut(8) {
        let t = turn(std::array::from_fn(|i| row[i]));
        row.copy_from_slice(&t);
    }
    for i in 0..8 {
        let t = turn(std::array::from_fn(|k| d[8 * k + i]));
        for (k, v) in t.into_iter().enumerate() {
            d[8 * k + i] = v;
        }
    }
    add::<S, 8>(&d, p, stride, depth);
}
