//! Prediction of intra blocks from the samples around them (ITU-T H.264, clause 8.3).

use super::Sample;

/// The samples around a block of `N`: up the left side from the bottom, the corner at `N`, then to
/// the right along the top and on over the next block. Predictions run along this line.
struct Edge([i32; 25]);

fn two(a: i32, b: i32) -> i32 {
    (a + b + 1) >> 1
}

fn three(a: i32, b: i32, c: i32) -> i32 {
    (a + 2 * b + c + 2) >> 2
}

/// Which samples around a block there are. A corner is only asked for where both sides are there,
/// or by the filter of the large blocks.
#[derive(Clone, Copy)]
pub(super) struct Near {
    pub left: bool,
    pub above: bool,
    pub corner: bool,
    pub right: bool,
}

impl Edge {
    fn read<S: Sample>(p: &[S], stride: usize, at: usize, n: usize, near: Near) -> Self {
        let mut e = [0; 25];
        if near.left {
            for y in 0..n {
                e[n - 1 - y] = p[at + y * stride - 1].get();
            }
        }
        if near.corner {
            e[n] = p[at - stride - 1].get();
        }
        if near.above {
            let top = &p[at - stride..];
            for x in 0..n {
                e[n + 1 + x] = top[x].get();
            }
            for x in n..2 * n {
                // The last sample stands in for a next block that is not there yet.
                e[n + 1 + x] = if near.right { top[x].get() } else { e[2 * n] };
            }
        }
        Self(e)
    }

    /// Clause 8.3.2.2.1, for the large blocks.
    fn smooth(&self, near: Near) -> Self {
        const N: usize = 8;
        let (e, mut f) = (&self.0, self.0);
        if near.above {
            let corner = if near.corner { e[N] } else { e[N + 1] };
            f[N + 1] = three(corner, e[N + 1], e[N + 2]);
            for i in N + 2..3 * N {
                f[i] = three(e[i - 1], e[i], e[i + 1]);
            }
            f[3 * N] = three(e[3 * N - 1], e[3 * N], e[3 * N]);
        }
        if near.left {
            let corner = if near.corner { e[N] } else { e[N - 1] };
            f[N - 1] = three(corner, e[N - 1], e[N - 2]);
            for i in 1..N - 1 {
                f[i] = three(e[i - 1], e[i], e[i + 1]);
            }
            f[0] = three(e[1], e[0], e[0]);
        }
        if near.corner {
            let beside = if near.left { e[N - 1] } else { e[N] };
            let over = if near.above { e[N + 1] } else { e[N] };
            f[N] = three(beside, e[N], over);
        }
        Self(f)
    }

    /// The sample at column `x` and row `y` of the block (clauses 8.3.1.2 and 8.3.2.2).
    #[inline(always)]
    fn at(&self, n: usize, mode: u8, x: usize, y: usize) -> i32 {
        let e = &self.0;
        let along = |c: usize| three(e[c - 1], e[c], e[c + 1]);
        match mode {
            0 => e[n + 1 + x],
            1 => e[n - 1 - y],
            3 if x + y == 2 * n - 2 => three(e[3 * n - 1], e[3 * n], e[3 * n]),
            3 => along(n + 2 + x + y),
            4 => along(n + x - y),
            // Steps down to the right: two columns for each row, or two rows for each column.
            5 if 2 * x + 1 >= y => {
                let c = n + x - y / 2;
                if y % 2 == 0 { two(e[c], e[c + 1]) } else { along(c) }
            }
            5 => along(n + 1 + 2 * x - y),
            6 if 2 * y + 1 >= x => {
                let c = n + x / 2 - y;
                if x % 2 == 0 { two(e[c], e[c - 1]) } else { along(c) }
            }
            6 => along(n + x - 1 - 2 * y),
            7 => {
                let c = n + 1 + x + y / 2;
                if y % 2 == 0 { two(e[c], e[c + 1]) } else { along(c + 1) }
            }
            _ => {
                let z = x + 2 * y;
                if z > 2 * n - 3 {
                    e[0]
                } else if z == 2 * n - 3 {
                    three(e[1], e[0], e[0])
                } else {
                    let c = n - 1 - z / 2;
                    if z % 2 == 0 { two(e[c], e[c - 1]) } else { along(c - 1) }
                }
            }
        }
    }

    fn dc(&self, n: usize, near: Near, depth: u32) -> i32 {
        let sum = |from: usize| self.0[from..from + n].iter().sum::<i32>();
        let log = n.trailing_zeros();
        let half = n as i32 / 2;
        match (near.left, near.above) {
            (true, true) => (sum(0) + sum(n + 1) + 2 * half) >> (log + 1),
            (true, false) => (sum(0) + half) >> log,
            (false, true) => (sum(n + 1) + half) >> log,
            _ => 1 << (depth - 1),
        }
    }
}

/// Fills one luma block of 4x4 or, `N` being 8, of 8x8 samples.
pub(super) fn block<S: Sample, const N: usize>(p: &mut [S], stride: usize, at: usize, mode: u8, near: Near, depth: u32) {
    let mut e = Edge::read(p, stride, at, N, near);
    if N == 8 {
        e = e.smooth(near);
    }
    let dc = if mode == 2 { e.dc(N, near, depth) } else { 0 };
    for y in 0..N {
        let row = &mut p[at + y * stride..][..N];
        for (x, s) in row.iter_mut().enumerate() {
            *s = S::put(if mode == 2 { dc } else { e.at(N, mode, x, y) });
        }
    }
}

/// Copies the row above or the column to the left over a whole block of `n`.
fn copy<S: Sample>(p: &mut [S], stride: usize, at: usize, n: usize, down: bool) {
    for y in 0..n {
        let to = at + y * stride;
        if down {
            p.copy_within(at - stride..at - stride + n, to);
        } else {
            let v = p[to - 1];
            p[to..to + n].fill(v);
        }
    }
}

/// The slope of the samples around a block of `n` in both directions (clauses 8.3.3.4 and 8.3.4.4).
fn plane<S: Sample>(p: &mut [S], stride: usize, at: usize, n: usize, depth: u32) {
    let half = n / 2;
    let over = |x: usize| p[at - stride - 1 + x].get();
    let beside = |y: usize| p[at + y * stride - stride - 1].get();
    let (mut h, mut v) = (0, 0);
    for i in 1..=half {
        h += i as i32 * (over(half + i) - over(half - i));
        v += i as i32 * (beside(half + i) - beside(half - i));
    }
    let slope = |s: i32| if n == 16 { (5 * s + 32) >> 6 } else { (34 * s + 32) >> 6 };
    let (b, c) = (slope(h), slope(v));
    let a = 16 * (over(n) + beside(n));
    let (middle, max) = (half as i32 - 1, (1 << depth) - 1);
    for y in 0..n {
        let from = a + c * (y as i32 - middle) + 16;
        for (x, s) in p[at + y * stride..][..n].iter_mut().enumerate() {
            *s = S::put(((from + b * (x as i32 - middle)) >> 5).clamp(0, max));
        }
    }
}

/// Fills the luma samples of a macroblock with one mode (clause 8.3.3).
pub(super) fn whole<S: Sample>(p: &mut [S], stride: usize, at: usize, mode: u8, near: Near, depth: u32) {
    match mode {
        0 | 1 => copy(p, stride, at, 16, mode == 0),
        3 => plane(p, stride, at, 16, depth),
        _ => {
            let over = || p[at - stride..][..16].iter().map(|s| s.get()).sum::<i32>();
            let beside = || (0..16).map(|y| p[at + y * stride - 1].get()).sum::<i32>();
            let dc = match (near.left, near.above) {
                (true, true) => (over() + beside() + 16) >> 5,
                (true, false) => (beside() + 8) >> 4,
                (false, true) => (over() + 8) >> 4,
                _ => 1 << (depth - 1),
            };
            for y in 0..16 {
                p[at + y * stride..][..16].fill(S::put(dc));
            }
        }
    }
}

/// Fills the samples of one chroma plane (clause 8.3.4).
pub(super) fn chroma<S: Sample>(p: &mut [S], stride: usize, at: usize, mode: u8, near: Near, depth: u32) {
    match mode {
        1 | 2 => return copy(p, stride, at, 8, mode == 2),
        3 => return plane(p, stride, at, 8, depth),
        _ => {}
    }
    let over = |x: usize| p[at - stride + x..][..4].iter().map(|s| s.get()).sum::<i32>();
    let beside = |y: usize| (y..y + 4).map(|y| p[at + y * stride - 1].get()).sum::<i32>();
    let dc = [(0, 0), (4, 0), (0, 4), (4, 4)].map(|(x, y)| match (near.left, near.above) {
        (false, false) => 1 << (depth - 1),
        (true, true) if x == y => (over(x) + beside(y) + 4) >> 3,
        // Off the diagonal, the side that is nearer to the block goes first.
        (left, above) => (if above && (y == 0 || !left) { over(x) } else { beside(y) } + 2) >> 2,
    });
    for y in 0..8 {
        let row = &mut p[at + y * stride..][..8];
        row[..4].fill(S::put(dc[y / 4 * 2]));
        row[4..].fill(S::put(dc[y / 4 * 2 + 1]));
    }
}
