//! The filter at the edges of blocks (ITU-T H.264, clause 8.7).

use super::h264_vectors::Motion;
use super::Sample;
use crate::media::native::h264::Filter;

#[rustfmt::skip]
const ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28, 32, 36, 40,
    45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
];
#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
    12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];
/// The most that samples change at an edge of strength 1 to 3 (table 8-17).
#[rustfmt::skip]
const MOST: [[u8; 52]; 3] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
        3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3,
        4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,
        6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25,
    ],
];

/// The chroma QP for a luma QP with the offset already added (table 8-15).
pub(super) fn chroma_qp(q: i32) -> i32 {
    const HIGH: [u8; 22] = [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39];
    if q < 30 { q } else { i32::from(HIGH[(q as usize - 30).min(21)]) }
}

/// What the filter asks about a macroblock.
#[derive(Clone, Copy, Default)]
pub(super) struct Info {
    pub qp: i8,
    pub slice: u16,
    pub intra: bool,
    pub large: bool,
    /// The 4x4 luma blocks with coefficients.
    pub coded: u16,
}

/// What the filter asks about a slice.
pub(super) struct Edges {
    pub filter: Filter,
    pub chroma_qp: [i32; 2],
}

/// How far block `i` of `a` moves unlike block `j` of `b`: another picture, another number of
/// vectors, or a whole sample or more apart.
fn moves_apart(a: &Motion, i: usize, b: &Motion, j: usize) -> bool {
    let quarter = |b: usize| b / 8 * 2 + b % 4 / 2;
    let (qi, qj) = (quarter(i), quarter(j));
    let (a0, a1) = (a.of[0][qi], a.of[1][qi]);
    let (b0, b1) = (b.of[0][qj], b.of[1][qj]);
    let far = |l: usize, k: usize| {
        let (v, w) = (a.mv[l][i], b.mv[k][j]);
        (0..2).any(|c| (i32::from(v[c]) - i32::from(w[c])).abs() >= 4)
    };
    let straight = || far(0, 0) || far(1, 1);
    let crossed = || far(0, 1) || far(1, 0);
    match (a0 == b0 && a1 == b1, a0 == b1 && a1 == b0) {
        (true, true) => straight() && crossed(),
        (true, false) => straight(),
        (false, true) => crossed(),
        _ => true,
    }
}

/// The thresholds of one edge.
struct Limits {
    alpha: i32,
    beta: i32,
    /// For the strengths 1 to 3.
    most: [i32; 3],
    max: i32,
}

impl Limits {
    /// `None` where nothing can change.
    fn new(qp: i32, offsets: [i32; 2], depth: u32) -> Option<Self> {
        let [a, b] = offsets.map(|o| (qp + o).clamp(0, 51) as usize);
        let up = |v: u8| i32::from(v) << (depth - 8);
        (ALPHA[a] > 0 && BETA[b] > 0).then(|| Self {
            alpha: up(ALPHA[a]),
            beta: up(BETA[b]),
            most: MOST.map(|m| up(m[a])),
            max: (1 << depth) - 1,
        })
    }
}

/// Filters four pieces of an edge, each of its own strength. `at` is the first sample behind the
/// edge, `across` the step over the edge, `along` the step to the next line, `lines` their number in
/// a piece.
#[allow(clippy::too_many_arguments)]
fn edge<S: Sample>(p: &mut [S], at: usize, across: usize, along: usize, lines: usize, strength: [u8; 4], l: &Limits, chroma: bool) {
    for (piece, s) in strength.into_iter().enumerate() {
        if s == 0 {
            continue;
        }
        for line in 0..lines {
            let q = at + (piece * lines + line) * along;
            let get = |i: usize| p[i].get();
            let (p1, p0, q0, q1) = (get(q - 2 * across), get(q - across), get(q), get(q + across));
            if (p0 - q0).abs() >= l.alpha || (p1 - p0).abs() >= l.beta || (q1 - q0).abs() >= l.beta {
                continue;
            }
            if chroma {
                let (a, b) = if s == 4 {
                    ((2 * p1 + p0 + q1 + 2) >> 2, (2 * q1 + q0 + p1 + 2) >> 2)
                } else {
                    let most = l.most[usize::from(s) - 1] + 1;
                    let d = (((q0 - p0) * 4 + p1 - q1 + 4) >> 3).clamp(-most, most);
                    ((p0 + d).clamp(0, l.max), (q0 - d).clamp(0, l.max))
                };
                (p[q - across], p[q]) = (S::put(a), S::put(b));
                continue;
            }
            let (p2, q2) = (get(q - 3 * across), get(q + 2 * across));
            let (smooth_p, smooth_q) = ((p2 - p0).abs() < l.beta, (q2 - q0).abs() < l.beta);
            if s < 4 {
                let small = l.most[usize::from(s) - 1];
                let most = small + i32::from(smooth_p) + i32::from(smooth_q);
                let d = (((q0 - p0) * 4 + p1 - q1 + 4) >> 3).clamp(-most, most);
                p[q - across] = S::put((p0 + d).clamp(0, l.max));
                p[q] = S::put((q0 - d).clamp(0, l.max));
                let middle = (p0 + q0 + 1) >> 1;
                if smooth_p {
                    p[q - 2 * across] = S::put(p1 + ((p2 + middle - 2 * p1) >> 1).clamp(-small, small));
                }
                if smooth_q {
                    p[q + across] = S::put(q1 + ((q2 + middle - 2 * q1) >> 1).clamp(-small, small));
                }
                continue;
            }
            let near = (p0 - q0).abs() < (l.alpha >> 2) + 2;
            if near && smooth_p {
                let p3 = get(q - 4 * across);
                p[q - across] = S::put((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                p[q - 2 * across] = S::put((p2 + p1 + p0 + q0 + 2) >> 2);
                p[q - 3 * across] = S::put((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            } else {
                p[q - across] = S::put((2 * p1 + p0 + q1 + 2) >> 2);
            }
            if near && smooth_q {
                let q3 = p[q + 3 * across].get();
                p[q] = S::put((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                p[q + across] = S::put((p0 + q0 + q1 + q2 + 2) >> 2);
                p[q + 2 * across] = S::put((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
            } else {
                p[q] = S::put((2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
    }
}

/// Filters a whole picture, macroblock after macroblock. The chroma planes are empty in a grey one.
pub(super) fn picture<S: Sample>(planes: &mut [Vec<S>; 3], width_mbs: usize, depth: u32, info: &[Info], motion: &[Motion], slices: &[Edges]) {
    let stride = 16 * width_mbs;
    for (at, me) in info.iter().enumerate() {
        let slice = &slices[usize::from(me.slice)];
        if slice.filter.off == 1 {
            continue;
        }
        let (x, y) = (at % width_mbs, at / width_mbs);
        let across_slices = slice.filter.off == 0;
        for flat in [false, true] {
            let next = if flat { y > 0 } else { x > 0 };
            let before = next.then(|| at - if flat { width_mbs } else { 1 }).filter(|&b| across_slices || info[b].slice == me.slice);
            for e in 0..4 {
                let other = if e == 0 { before } else { (!me.large || e == 2).then_some(at) };
                let Some(o) = other else { continue };
                let you = &info[o];
                let strength: [u8; 4] = if me.intra || you.intra {
                    [if e == 0 { 4 } else { 3 }; 4]
                } else {
                    std::array::from_fn(|k| {
                        let (i, j) = if flat { (4 * e + k, 4 * ((e + 3) % 4) + k) } else { (4 * k + e, 4 * k + (e + 3) % 4) };
                        if (me.coded >> i | you.coded >> j) & 1 == 1 {
                            2
                        } else {
                            u8::from(moves_apart(&motion[at], i, &motion[o], j))
                        }
                    })
                };
                if strength == [0; 4] {
                    continue;
                }
                let start = 16 * (y * stride + x);
                let (across, along) = if flat { (stride, 1) } else { (1, stride) };
                let (p, q) = (i32::from(you.qp), i32::from(me.qp));
                if let Some(l) = Limits::new((p + q + 1) >> 1, slice.filter.offsets, depth) {
                    edge(&mut planes[0], start + 4 * e * across, across, along, 4, strength, &l, false);
                }
                if e % 2 == 1 || planes[1].is_empty() {
                    continue;
                }
                let stride = stride / 2;
                let start = 8 * (y * stride + x);
                let (across, along) = if flat { (stride, 1) } else { (1, stride) };
                for (plane, offset) in planes[1..].iter_mut().zip(slice.chroma_qp) {
                    let [p, q] = [p, q].map(|v| chroma_qp((v + offset).clamp(-6 * (depth as i32 - 8), 51)));
                    if let Some(l) = Limits::new((p + q + 1) >> 1, slice.filter.offsets, depth) {
                        edge(plane, start + 2 * e * across, across, along, 2, strength, &l, true);
                    }
                }
            }
        }
    }
}
