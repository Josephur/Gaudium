//! Prediction of intra blocks from the samples around them (ITU-T H.265, clause 8.4.4.2).

use super::Sample;

const PLANAR: u8 = 0;
pub(super) const DC: u8 = 1;

/// How far a direction moves in one row, in 1/32 samples (table 8-5), from mode 2 on.
#[rustfmt::skip]
const ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26,
    -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];
/// The way back for modes 11 to 25 (table 8-6).
const BACK: [i32; 15] = [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];

/// The mode of a luma block from the three likely ones (clause 8.4.2). `near`: the modes to the left and
/// above; `rest`: the number among the others, or the place in the list.
pub(super) fn mode(near: [u8; 2], likely: Option<usize>, rest: u8) -> u8 {
    let [a, b] = near;
    let mut list = if a == b {
        if a < 2 { [PLANAR, DC, 26] } else { [a, 2 + (a + 29) % 32, 2 + (a - 2 + 1) % 32] }
    } else {
        [a, b, if a != PLANAR && b != PLANAR { PLANAR } else if a != DC && b != DC { DC } else { 26 }]
    };
    if let Some(i) = likely {
        return list[i];
    }
    list.sort_unstable();
    list.into_iter().fold(rest, |m, l| if m >= l { m + 1 } else { m })
}

/// The mode of chroma (clause 8.4.3). `sent` 4 is the one of luma.
pub(super) fn chroma_mode(sent: usize, luma: u8) -> u8 {
    match [PLANAR, 26, 10, DC].get(sent) {
        None => luma,
        Some(&m) if m == luma => 34,
        Some(&m) => m,
    }
}

/// What a prediction depends on.
pub(super) struct Rules {
    pub mode: u8,
    pub luma: bool,
    pub depth: u32,
    /// Large blocks may be smoothed with a straight line.
    pub strong: bool,
}

/// Which samples around a block there are, in steps of the block's `unit`: bit 0 is the lowest one to
/// the left, then up to the corner, and on to the right.
pub(super) type Known = u64;

/// Predicts the block of `N` by `N` samples at `at`.
pub(super) fn block<S: Sample, const N: usize>(p: &mut [S], stride: usize, at: usize, known: Known, unit: usize, r: &Rules) {
    // Up the left side from the bottom, the corner at `2 * N`, then to the right along the top.
    let mut e = [0u16; 129];
    read::<S, N>(p, stride, at, known, unit, r.depth, &mut e);
    if r.luma && N > 4 && r.mode != DC {
        let away = (i32::from(r.mode) - 26).abs().min((i32::from(r.mode) - 10).abs());
        if away > [7, 1, 0][N.trailing_zeros() as usize - 3] {
            smooth::<N>(&mut e, r);
        }
    }
    let max = (1 << r.depth) - 1;
    let (left, top) = (|y: usize| i32::from(e[2 * N - 1 - y]), |x: usize| i32::from(e[2 * N + 1 + x]));
    let rows = p[at..].chunks_mut(stride).take(N);
    // Blocks of luma get a soft edge to the samples they come from.
    let soft = r.luma && N < 32;
    if r.mode == PLANAR {
        let shift = N.trailing_zeros() + 1;
        let (n, right, below) = (N as i32, top(N), left(N));
        for (y, row) in rows.enumerate() {
            let y1 = y as i32 + 1;
            for (x, s) in row[..N].iter_mut().enumerate() {
                let x1 = x as i32 + 1;
                *s = S::put(((n - x1) * left(y) + x1 * right + (n - y1) * top(x) + y1 * below + n) >> shift);
            }
        }
    } else if r.mode == DC {
        let sum: i32 = (0..N).map(|i| left(i) + top(i)).sum();
        let dc = (sum + N as i32) >> (N.trailing_zeros() + 1);
        for (y, row) in rows.enumerate() {
            row[..N].fill(S::put(dc));
            if soft {
                row[0] = S::put((left(y) + 3 * dc + 2) >> 2);
                if y == 0 {
                    row[0] = S::put((left(0) + 2 * dc + top(0) + 2) >> 2);
                    for x in 1..N {
                        row[x] = S::put((top(x) + 3 * dc + 2) >> 2);
                    }
                }
            }
        }
    } else {
        // Modes from 18 on look up, the others to the left, which is the same picture mirrored.
        let up = r.mode >= 18;
        let angle = ANGLE[usize::from(r.mode) - 2];
        // The samples along the main side; the corner is number `N`.
        let mut line = [0i32; 97];
        let side = |i: usize, up: bool| i32::from(if up { e[2 * N + i] } else { e[2 * N - i] });
        for (i, v) in line[N..N + 2 * N + 1].iter_mut().enumerate() {
            *v = side(i, up);
        }
        if angle < 0 {
            let back = BACK[usize::from(r.mode) - 11];
            for i in 1..=(N as i32 * -angle) >> 5 {
                line[N - i as usize] = side(((-i * back + 128) >> 8) as usize, !up);
            }
        }
        let mut out = [[0i32; N]; N];
        for (k, out) in out.iter_mut().enumerate() {
            let way = (k as i32 + 1) * angle;
            let (whole, part) = ((N as i32 + 1 + (way >> 5)) as usize, way & 31);
            let from = &line[whole..whole + N + usize::from(part > 0)];
            if part == 0 {
                out.copy_from_slice(from);
            } else {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = ((32 - part) * from[i] + part * from[i + 1] + 16) >> 5;
                }
            }
        }
        if angle == 0 && soft {
            for (k, out) in out.iter_mut().enumerate() {
                out[0] = (side(1, up) + ((side(k + 1, !up) - side(0, up)) >> 1)).clamp(0, max);
            }
        }
        for (y, row) in rows.enumerate() {
            for (x, s) in row[..N].iter_mut().enumerate() {
                *s = S::put(if up { out[y][x] } else { out[x][y] });
            }
        }
    }
}

/// Reads the samples around a block; a missing one is the same as the one before it (clause 8.4.4.2.2).
fn read<S: Sample, const N: usize>(p: &[S], stride: usize, at: usize, known: Known, unit: usize, depth: u32, e: &mut [u16; 129]) {
    let units = 2 * N / unit;
    if known == 0 {
        e[..4 * N + 1].fill(1 << (depth - 1));
        return;
    }
    let has = |i: usize| known >> i & 1 == 1;
    for i in (0..units).filter(|&i| has(i)) {
        for k in i * unit..(i + 1) * unit {
            e[k] = p[at + (2 * N - 1 - k) * stride - 1].get() as u16;
        }
    }
    if has(units) {
        e[2 * N] = p[at - stride - 1].get() as u16;
    }
    for i in (0..units).filter(|&i| has(units + 1 + i)) {
        for x in i * unit..(i + 1) * unit {
            e[2 * N + 1 + x] = p[at - stride + x].get() as u16;
        }
    }
    if known == (1 << (2 * units + 1)) - 1 {
        return;
    }
    // The first sample of a unit, along the line.
    let start = |i: usize| if i <= units { i * unit } else { 2 * N + 1 + (i - units - 1) * unit };
    let first = known.trailing_zeros() as usize;
    let v = e[start(first)];
    e[..start(first)].fill(v);
    for i in (first + 1..=2 * units).filter(|&i| !has(i)) {
        let (from, to) = (start(i), start(i + 1));
        let v = e[from - 1];
        e[from..to].fill(v);
    }
}

/// Clause 8.4.4.2.3.
fn smooth<const N: usize>(e: &mut [u16; 129], r: &Rules) {
    let last = 4 * N;
    let [a, m, b] = [0, 2 * N, last].map(|i| i32::from(e[i]));
    let straight = |end: i32, middle: usize| (m + end - 2 * i32::from(e[middle])).abs() < 1 << (r.depth - 5);
    if r.strong && N == 32 && straight(b, 3 * N) && straight(a, N) {
        for i in 1..64 {
            e[i] = (((64 - i as i32) * a + i as i32 * m + 32) >> 6) as u16;
            e[64 + i] = (((64 - i as i32) * m + i as i32 * b + 32) >> 6) as u16;
        }
        return;
    }
    let mut before = e[0];
    for i in 1..last {
        let v = e[i];
        e[i] = (before + 2 * v + e[i + 1] + 2) >> 2;
        before = v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn likely_modes_come_first() {
        assert_eq!((0..3).map(|i| mode([1, 1], Some(i), 0)).collect::<Vec<_>>(), [0, 1, 26]);
        assert_eq!((0..3).map(|i| mode([2, 2], Some(i), 0)).collect::<Vec<_>>(), [2, 33, 3]);
        assert_eq!((0..3).map(|i| mode([34, 34], Some(i), 0)).collect::<Vec<_>>(), [34, 33, 3]);
        assert_eq!((0..3).map(|i| mode([0, 10], Some(i), 0)).collect::<Vec<_>>(), [0, 10, 1]);
        // The other 32 modes, each one once.
        let all = (0..32).map(|r| mode([26, 10], None, r)).collect::<Vec<_>>();
        assert_eq!(all, (0..35).filter(|m| ![0, 10, 26].contains(m)).collect::<Vec<_>>());
        assert_eq!([0, 1, 2, 3, 4].map(|s| chroma_mode(s, 10)), [0, 26, 34, 1, 10]);
    }

    /// The formulas of the standard, sample by sample.
    fn plainly(p: &dyn Fn(i32, i32) -> i32, n: i32, r: &Rules) -> Vec<i32> {
        let max = (1 << r.depth) - 1;
        let log = n.trailing_zeros();
        let mut out = Vec::new();
        for y in 0..n {
            for x in 0..n {
                out.push(match r.mode {
                    0 => ((n - 1 - x) * p(-1, y) + (x + 1) * p(n, -1) + (n - 1 - y) * p(x, -1) + (y + 1) * p(-1, n) + n) >> (log + 1),
                    1 => {
                        let dc = ((0..n).map(|i| p(i, -1) + p(-1, i)).sum::<i32>() + n) >> (log + 1);
                        match (x, y) {
                            _ if !r.luma || n == 32 => dc,
                            (0, 0) => (p(-1, 0) + 2 * dc + p(0, -1) + 2) >> 2,
                            (_, 0) => (p(x, -1) + 3 * dc + 2) >> 2,
                            (0, _) => (p(-1, y) + 3 * dc + 2) >> 2,
                            _ => dc,
                        }
                    }
                    m => {
                        let up = m >= 18;
                        let angle = ANGLE[usize::from(m) - 2];
                        let at = |i: i32| match i {
                            0.. => if up { p(-1 + i, -1) } else { p(-1, -1 + i) },
                            _ => {
                                let k = -1 + ((i * BACK[usize::from(m) - 11] + 128) >> 8);
                                if up { p(-1, k) } else { p(k, -1) }
                            }
                        };
                        let (a, b) = if up { (x, y) } else { (y, x) };
                        let (i, f) = (((b + 1) * angle) >> 5, ((b + 1) * angle) & 31);
                        if angle == 0 && r.luma && n < 32 && a == 0 {
                            let (main, side) = if up { (p(x, -1), p(-1, y)) } else { (p(-1, y), p(x, -1)) };
                            (main + ((side - p(-1, -1)) >> 1)).clamp(0, max)
                        } else if f != 0 {
                            ((32 - f) * at(a + i + 1) + f * at(a + i + 2) + 16) >> 5
                        } else {
                            at(a + i + 1)
                        }
                    }
                });
            }
        }
        out
    }

    fn all_modes<const N: usize>() {
        const W: usize = 80;
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed >> 16
        };
        for mode in 0..35 {
            let mut p: Vec<u16> = (0..W * W).map(|_| (next() % 1024) as u16).collect();
            let before = p.clone();
            // Chroma is not smoothed, so that this checks the prediction alone; soft edges come with 4x4 luma.
            let r = Rules { mode, luma: N == 4, depth: 10, strong: false };
            let at = 8 * W + 8;
            block::<_, N>(&mut p, W, at, (1 << (4 * N / 4 + 1)) - 1, 4, &r);
            let around = |x: i32, y: i32| i32::from(before[((8 + y) * W as i32 + 8 + x) as usize]);
            let want = plainly(&around, N as i32, &r);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(i32::from(p[at + i / N * W + i % N]), *w, "size {N}, mode {mode}, sample {i}");
            }
            assert!((0..W * W).filter(|i| p[*i] != before[*i]).all(|i| (8..8 + N).contains(&(i % W)) && (8..8 + N).contains(&(i / W))));
        }
    }

    #[test]
    fn predictions_are_the_formulas_of_the_standard() {
        all_modes::<4>();
        all_modes::<8>();
        all_modes::<16>();
        all_modes::<32>();
    }

    #[test]
    fn missing_samples_repeat_the_last_one() {
        let mut p = vec![0u8; 32 * 32];
        for (i, s) in p.iter_mut().enumerate() {
            *s = (i % 32 + 8 * (i / 32)) as u8;
        }
        let mut e = [0; 129];
        // Only the unit above the block: everything to the left takes its first sample, the right its last.
        read::<_, 4>(&p, 32, 8 * 32 + 8, 1 << 3, 4, 8, &mut e);
        assert_eq!(e[..17], [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 65, 66, 67, 67, 67, 67, 67].map(|v: u16| v));
        read::<_, 4>(&p, 32, 8 * 32 + 8, 0, 4, 8, &mut e);
        assert_eq!(e[..17], [128; 17]);
    }

    #[test]
    fn large_even_blocks_become_a_straight_line() {
        let r = Rules { mode: 0, luma: true, depth: 8, strong: true };
        let mut e: [u16; 129] = std::array::from_fn(|i| 100 + (i % 3) as u16);
        (e[0], e[32], e[64], e[96], e[128]) = (100, 110, 120, 100, 80);
        smooth::<32>(&mut e, &r);
        assert_eq!([e[0], e[16], e[64], e[80], e[128]], [100, 105, 120, 110, 80]);
    }
}
