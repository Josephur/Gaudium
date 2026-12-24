//! What happens to a picture after its blocks are drawn: the edges are smoothed and the samples of each
//! coding tree block get offsets (ITU-T H.265, clause 8.7).

use super::hevc_cabac::Offsets;
use super::hevc_residual::chroma_qp;
use super::Sample;

/// How the samples of a slice are filtered.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Rules {
    /// No edges are smoothed.
    pub off: bool,
    /// Halves of the offsets to the thresholds.
    pub beta_tc: [i32; 2],
    /// Filters may look over the left and upper border of the slice.
    pub across: bool,
    /// The number of its first coding tree block.
    pub first: u32,
    /// Offsets of the picture, without those of the slice.
    pub chroma_qp: [i32; 2],
}

/// What is known of 8x8 luma samples.
#[derive(Clone, Copy, Default)]
pub(super) struct Unit {
    pub qp: i8,
    /// Depth in the coding tree.
    pub depth: u8,
    pub intra: bool,
    pub skipped: bool,
    /// No filter changes the samples.
    pub kept: bool,
}

/// A drawn picture before its filters.
pub(super) struct Drawn<'a> {
    pub width: usize,
    pub height: usize,
    pub depth: [u32; 2],
    /// Size of a coding tree block as a power of two.
    pub ctb: u32,
    /// By 8x8 samples.
    pub units: &'a [Unit],
    /// Strengths of vertical and of horizontal edges, by 4x4 samples: of the left and of the upper side.
    pub edges: &'a [Vec<u8>; 2],
    /// By coding tree block: which of the slices, tile, and offsets of the three planes.
    pub slice: &'a [u16],
    pub tile: &'a [u16],
    pub offsets: &'a [[Offsets; 3]],
    pub slices: &'a [Rules],
    pub across_tiles: bool,
}

/// Table 8-12.
#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34,
    36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
#[rustfmt::skip]
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

impl Drawn<'_> {
    fn ctbs(&self) -> usize {
        self.width.div_ceil(1 << self.ctb)
    }

    /// The coding tree block of a luma sample.
    fn block(&self, x: usize, y: usize) -> usize {
        (y >> self.ctb) * self.ctbs() + (x >> self.ctb)
    }

    fn unit(&self, x: usize, y: usize) -> &Unit {
        &self.units[(y >> 3) * (self.width >> 3) + (x >> 3)]
    }

    /// Clause 8.7.2: all vertical edges, then all horizontal ones.
    pub fn smooth<S: Sample>(&self, planes: &mut [Vec<S>; 3]) {
        for (way, edges) in self.edges.iter().enumerate() {
            let row = self.width / 4;
            for (i, &strength) in edges.iter().enumerate().filter(|e| *e.1 > 0) {
                let (x, y) = (4 * (i % row), 4 * (i / row));
                let (px, py) = if way == 0 { (x - 1, y) } else { (x, y - 1) };
                let (p, q) = (self.unit(px, py), self.unit(x, y));
                let rules = &self.slices[usize::from(self.slice[self.block(x, y)])];
                let qp = (i32::from(p.qp) + i32::from(q.qp) + 1) >> 1;
                let keep = [p.kept, q.kept];
                let tc = |q: i32, depth: u32| i32::from(TC[(q + 2 * (i32::from(strength) - 1) + 2 * rules.beta_tc[1]).clamp(0, 53) as usize]) << (depth - 8);
                let steps = |stride: usize| if way == 0 { (1, stride) } else { (stride, 1) };
                let beta = i32::from(BETA[(qp + 2 * rules.beta_tc[0]).clamp(0, 51) as usize]) << (self.depth[0] - 8);
                luma(&mut planes[0], y * self.width + x, steps(self.width), beta, tc(qp, self.depth[0]), keep, (1 << self.depth[0]) - 1);
                // Edges of chroma are 8 samples apart, and only those of intra blocks count.
                if strength == 2 && (if way == 0 { x } else { y }) % 16 == 0 && (if way == 0 { y } else { x }) % 8 == 0 {
                    let stride = self.width / 2;
                    for (plane, offset) in planes[1..].iter_mut().zip(rules.chroma_qp) {
                        let tc = tc(chroma_qp(qp + offset), self.depth[1]);
                        chroma(plane, y / 2 * stride + x / 2, steps(stride), tc, keep, (1 << self.depth[1]) - 1);
                    }
                }
            }
        }
    }

    /// Clause 8.7.3.
    pub fn offset<S: Sample>(&self, planes: &mut [Vec<S>; 3]) {
        for (i, plane) in planes.iter_mut().enumerate() {
            if self.offsets.iter().all(|o| o[i] == Offsets::None) {
                continue;
            }
            let from = plane.clone();
            for (b, o) in self.offsets.iter().enumerate() {
                self.offset_block(&from, plane, i, b, &o[i]);
            }
        }
    }

    // TODO(rusty-bends-overhaul): a sample is only compared with samples inside the picture.
    fn offset_block<S: Sample>(&self, from: &[S], to: &mut [S], plane: usize, b: usize, o: &Offsets) {
        let half = usize::from(plane > 0);
        let depth = self.depth[half];
        let (stride, size) = (self.width >> half, (1usize << self.ctb) >> half);
        let height = self.height >> half;
        let (bx, by) = (b % self.ctbs(), b / self.ctbs());
        let (x0, y0) = (bx * size, by * size);
        let (x1, y1) = ((x0 + size).min(stride), (y0 + size).min(height));
        let max = (1 << depth) - 1;
        match o {
            Offsets::None => return,
            Offsets::Band { first, by } => {
                let mut add = [0i32; 32];
                for (k, &v) in by.iter().enumerate() {
                    add[(usize::from(*first) + k) & 31] = i32::from(v);
                }
                for y in y0..y1 {
                    for (s, d) in from[y * stride + x0..y * stride + x1].iter().zip(&mut to[y * stride + x0..]) {
                        *d = S::put((s.get() + add[(s.get() >> (depth - 5)) as usize & 31]).clamp(0, max));
                    }
                }
            }
            Offsets::Edge { class, by: v } => {
                // By how many of the two others are larger or smaller: a valley, a corner, flat, a corner, a peak.
                let add = [v[0], v[1], 0, v[2], v[3]].map(i32::from);
                let (dx, dy) = [(1isize, 0isize), (0, 1), (1, 1), (-1, 1)][usize::from(*class)];
                let step = dy * stride as isize + dx;
                // Whether the blocks around may be looked at: by row, then column.
                let near: [[bool; 3]; 3] = std::array::from_fn(|r| {
                    std::array::from_fn(|c| self.sees(bx, by, c as isize - 1, r as isize - 1))
                });
                let side = |v: isize, end: usize, whole: usize| if v < 0 { 0 } else if v as usize >= end && end < whole { 2 } else { 1 };
                for y in y0..y1 {
                    let edge_row = y == y0 || y + 1 == y1;
                    for x in x0..x1 {
                        if edge_row || x == x0 || x + 1 == x1 {
                            let ok = [-1, 1].into_iter().all(|k| {
                                let (nx, ny) = (x as isize + k * dx, y as isize + k * dy);
                                let inside = nx >= 0 && ny >= 0 && (nx as usize) < stride && (ny as usize) < height;
                                inside && near[side(ny - y0 as isize, y1 - y0, height)][side(nx - x0 as isize, x1 - x0, stride)]
                            });
                            if !ok {
                                continue;
                            }
                        }
                        let at = y * stride + x;
                        let s = from[at].get();
                        let [a, b] = [at as isize - step, at as isize + step].map(|i| (s - from[i as usize].get()).signum());
                        to[at] = S::put((s + add[(2 + a + b) as usize]).clamp(0, max));
                    }
                }
            }
        }
        // Blocks that no filter may change get their samples back.
        let unit = 8 >> half;
        for y in (y0..y1).step_by(unit) {
            for x in (x0..x1).step_by(unit).filter(|&x| self.unit(x << half, y << half).kept) {
                for at in (y..y + unit).map(|y| y * stride + x) {
                    to[at..at + unit].copy_from_slice(&from[at..at + unit]);
                }
            }
        }
    }

    /// Whether the offsets of a coding tree block may look at another one next to it.
    fn sees(&self, bx: usize, by: usize, dx: isize, dy: isize) -> bool {
        let (w, h) = (self.ctbs(), self.height.div_ceil(1 << self.ctb));
        let (x, y) = (bx as isize + dx, by as isize + dy);
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
            return false;
        }
        let (me, other) = (by * w + bx, y as usize * w + x as usize);
        if !self.across_tiles && self.tile[me] != self.tile[other] {
            return false;
        }
        // The later slice decides.
        let (a, b) = (self.slice[me], self.slice[other]);
        a == b || self.slices[usize::from(a.max(b))].across
    }
}

/// One edge of four luma samples (clauses 8.7.2.5.3, 8.7.2.5.6 and 8.7.2.5.7). `steps`: over the edge and
/// along it.
fn luma<S: Sample>(d: &mut [S], at: usize, (over, along): (usize, usize), beta: i32, tc: i32, keep: [bool; 2], max: i32) {
    // The samples before the edge are `p`, those after it `q`, the nearest first.
    let line = |d: &[S], k: usize| {
        let q0 = at + k * along;
        let p: [i32; 4] = std::array::from_fn(|i| d[q0 - (i + 1) * over].get());
        let q: [i32; 4] = std::array::from_fn(|i| d[q0 + i * over].get());
        (p, q)
    };
    let bend = |v: &[i32; 4]| (v[2] - 2 * v[1] + v[0]).abs();
    let ends = [line(d, 0), line(d, 3)];
    let bends = ends.each_ref().map(|(p, q)| [bend(p), bend(q)]);
    if bends.iter().flatten().sum::<i32>() >= beta {
        return;
    }
    let flat = |(p, q): &([i32; 4], [i32; 4]), b: &[i32; 2]| {
        2 * (b[0] + b[1]) < beta >> 2 && (p[3] - p[0]).abs() + (q[0] - q[3]).abs() < beta >> 3 && (p[0] - q[0]).abs() < (5 * tc + 1) >> 1
    };
    let strong = flat(&ends[0], &bends[0]) && flat(&ends[1], &bends[1]);
    let side = (beta + (beta >> 1)) >> 3;
    let second = [bends[0][0] + bends[1][0] < side, bends[0][1] + bends[1][1] < side];
    for k in 0..4 {
        let (p, q) = line(d, k);
        let q0 = at + k * along;
        // What the samples of one side become; `s` is that side.
        let mut put = |s: usize, i: usize, v: i32| {
            if !keep[s] {
                d[if s == 0 { q0 - (i + 1) * over } else { q0 + i * over }] = S::put(v);
            }
        };
        if strong {
            for (s, (a, b)) in [(&p, &q), (&q, &p)].into_iter().enumerate() {
                let near = |i: usize, v: i32| v.clamp(a[i] - 2 * tc, a[i] + 2 * tc);
                put(s, 0, near(0, (a[2] + 2 * a[1] + 2 * a[0] + 2 * b[0] + b[1] + 4) >> 3));
                put(s, 1, near(1, (a[2] + a[1] + a[0] + b[0] + 2) >> 2));
                put(s, 2, near(2, (2 * a[3] + 3 * a[2] + a[1] + a[0] + b[0] + 4) >> 3));
            }
            continue;
        }
        let delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
        if delta.abs() >= 10 * tc {
            continue;
        }
        let delta = delta.clamp(-tc, tc);
        for (s, (a, delta)) in [(&p, delta), (&q, -delta)].into_iter().enumerate() {
            put(s, 0, (a[0] + delta).clamp(0, max));
            if second[s] {
                let half = tc >> 1;
                let more = ((((a[2] + a[0] + 1) >> 1) - a[1] + delta) >> 1).clamp(-half, half);
                put(s, 1, (a[1] + more).clamp(0, max));
            }
        }
    }
}

/// One edge of four chroma samples (clause 8.7.2.5.8).
fn chroma<S: Sample>(d: &mut [S], at: usize, (over, along): (usize, usize), tc: i32, keep: [bool; 2], max: i32) {
    if tc == 0 {
        return;
    }
    for q0 in (0..4).map(|k| at + k * along) {
        let [p1, p, q, q1] = [q0 - 2 * over, q0 - over, q0, q0 + over].map(|i| d[i].get());
        let delta = ((((q - p) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !keep[0] {
            d[q0 - over] = S::put((p + delta).clamp(0, max));
        }
        if !keep[1] {
            d[q0] = S::put((q - delta).clamp(0, max));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_step_becomes_a_ramp() {
        let mut d: Vec<u8> = (0..4).flat_map(|_| [100, 100, 100, 100, 104, 104, 104, 104]).collect();
        let before = d.clone();
        luma(&mut d, 4, (1, 8), 64, 10, [false; 2], 255);
        assert_eq!(d[..8], [100, 101, 101, 102, 103, 103, 104, 104]);
        assert_eq!(d[8..16], d[..8]);
        // The same edge lying down, with one side that nothing may change.
        let mut d: Vec<u8> = (0..32).map(|i| before[i / 4]).collect();
        luma(&mut d, 16, (4, 1), 64, 10, [true, false], 255);
        assert_eq!(d.iter().step_by(4).copied().collect::<Vec<_>>(), [100, 100, 100, 100, 103, 103, 104, 104]);
        // A real edge stays.
        let mut d: Vec<u8> = (0..4).flat_map(|_| [10, 10, 10, 10, 200, 200, 200, 200]).collect();
        let before = d.clone();
        luma(&mut d, 4, (1, 8), 64, 5, [false; 2], 255);
        assert_eq!(d, before);
    }

    #[test]
    fn offsets_stay_inside_the_picture() {
        let w = 32;
        let offsets = [[Offsets::Edge { class: 0, by: [3, 2, -2, -3] }, Offsets::None, Offsets::None], [Offsets::None; 3], [Offsets::None; 3], [Offsets::None; 3]];
        let slices = [Rules { off: true, beta_tc: [0; 2], across: false, first: 0, chroma_qp: [0; 2] }];
        let mut d = Drawn {
            width: w,
            height: w,
            depth: [8; 2],
            ctb: 4,
            units: &[Unit::default(); 16],
            edges: &[vec![0; 64], vec![0; 64]],
            slice: &[0; 4],
            tile: &[0, 1, 0, 1],
            offsets: &offsets,
            slices: &slices,
            across_tiles: true,
        };
        // Columns of 10 and 20 in turns.
        let plane: Vec<u8> = (0..w * w).map(|i| 10 + 10 * (i % 2) as u8).collect();
        let mut out = [plane.clone(), vec![0; 256], vec![0; 256]];
        d.offset(&mut out);
        // The first column has no sample to its left. Valleys rise and peaks sink.
        assert_eq!(out[0][..5], [10, 17, 13, 17, 13]);
        assert_eq!(out[0][14..18], [13, 17, 10, 20]);
        assert_eq!(out[0][16 * w..], plane[16 * w..]);
        // The last column would need a sample of another tile.
        d.across_tiles = false;
        let mut out = [plane.clone(), vec![0; 256], vec![0; 256]];
        d.offset(&mut out);
        assert_eq!(out[0][14..18], [13, 20, 10, 20]);
    }
}
