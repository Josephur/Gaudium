//! What a block adds to its prediction (ITU-T H.265, clauses 8.6.2 to 8.6.4).

use super::Sample;
use crate::media::native::hevc::{up_right, Scaling};

/// The first half of the transform matrix, a row for each frequency (equation 8-319). The second half
/// mirrors it, with the other sign in odd rows. Smaller transforms use every second, fourth or eighth row.
#[rustfmt::skip]
const MATRIX: [[i32; 16]; 32] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90],
    [90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87],
    [85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80],
    [78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70],
    [67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57],
    [54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43],
    [38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25],
    [22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9],
    [4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90],
];

/// The transform of 4x4 luma blocks inside a picture (equation 8-316).
const SINE: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// The quantisation parameter of chroma (table 8-10).
pub(super) fn chroma_qp(q: i32) -> i32 {
    const MIDDLE: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    match q {
        ..30 => q,
        30..44 => MIDDLE[q as usize - 30],
        _ => q - 6,
    }
}

const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

/// The values of a block that are not zero, with their places: row times width plus column.
pub(super) struct Levels {
    pub n: usize,
    pub at: [u16; 1024],
    pub value: [i16; 1024],
}

impl Levels {
    pub fn new() -> Self {
        Self { n: 0, at: [0; 1024], value: [0; 1024] }
    }
}

/// How the values of a block become samples.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum How {
    /// As they are.
    Bypass,
    /// Scaled only.
    Skip,
    Sine,
    Cosine,
}

/// Scaling factors by block size (4 to 32), matrix and place; `None` when all are 16.
pub(super) struct Factors(Option<Box<[[Vec<u8>; 6]; 4]>>);

impl Factors {
    /// Clause 7.4.5.
    pub fn new(lists: Option<&Scaling>) -> Self {
        Self(lists.map(|s| {
            Box::new(std::array::from_fn(|size| {
                let n = 4 << size;
                // One value of the list stands for this many places on each side.
                let (side, step) = if size == 0 { (4, 1) } else { (8, n / 8) };
                std::array::from_fn(|m| {
                    let mut f = vec![0; n * n];
                    for (&v, (x, y)) in s.lists[size][m].iter().zip(up_right(side)) {
                        for row in f.chunks_exact_mut(n).skip(y * step).take(step) {
                            row[x * step..][..step].fill(v);
                        }
                    }
                    if size > 1 {
                        f[0] = s.dc[size][m];
                    }
                    f
                })
            }))
        }))
    }
}

/// Room to work in, zero between two blocks.
pub(super) struct Room {
    d: [i32; 1024],
}

impl Room {
    pub fn new() -> Self {
        Self { d: [0; 1024] }
    }
}

/// One block: its size as a power of two, how it is coded, its quantisation parameter, and which list
/// of factors it uses (0 to 2 for luma, Cb and Cr inside a picture, 3 to 5 between pictures).
pub(super) struct Block {
    pub log: u32,
    pub how: How,
    pub qp: i32,
    pub list: usize,
    pub depth: u32,
}

/// Adds a block to its prediction.
pub(super) fn add<S: Sample>(b: &Block, levels: &Levels, factors: &Factors, room: &mut Room, to: &mut [S], stride: usize) {
    let n = 1usize << b.log;
    let max = (1 << b.depth) - 1;
    let set = |s: &mut S, r: i32| *s = S::put((s.get() + r).clamp(0, max));
    let coded = || levels.at[..levels.n].iter().map(|&a| usize::from(a)).zip(&levels.value[..levels.n]);
    if b.how == How::Bypass {
        for (at, &v) in coded() {
            set(&mut to[(at >> b.log) * stride + (at & (n - 1))], i32::from(v));
        }
        return;
    }
    let shift = b.depth + b.log - 5;
    let scale = LEVEL_SCALE[(b.qp % 6) as usize] << (b.qp / 6);
    let list = factors.0.as_ref().filter(|_| b.how != How::Skip || n == 4).map(|f| &f[b.log as usize - 2][b.list]);
    let scaled = |at: usize, v: i16| {
        let m = list.map_or(16, |l| i64::from(l[at]));
        ((i64::from(v) * m * scale + (1 << (shift - 1))) >> shift).clamp(-32768, 32767) as i32
    };
    let last = 20 - b.depth;
    let round = 1 << (last - 1);
    if b.how == How::Skip {
        for (at, &v) in coded() {
            set(&mut to[(at >> b.log) * stride + (at & (n - 1))], ((scaled(at, v) << (5 + b.log)) + round) >> last);
        }
        return;
    }
    if b.how == How::Cosine && levels.n == 1 && levels.at[0] == 0 {
        // One value for the whole block.
        let g = (64 * scaled(0, levels.value[0]) + 64) >> 7;
        let r = (64 * g + round) >> last;
        for row in to.chunks_mut(stride).take(n) {
            row[..n].iter_mut().for_each(|s| set(s, r));
        }
        return;
    }
    let (mut rows, mut columns) = (0, 0);
    for (at, &v) in coded() {
        room.d[at] = scaled(at, v);
        rows = rows.max(at >> b.log);
        columns = columns.max(at & (n - 1));
    }
    match (b.how, n) {
        (How::Sine, _) => both::<S, 4>(sine, &mut room.d, [4, 4], last, max, to, stride),
        (_, 4) => both::<S, 4>(cosine::<4>, &mut room.d, [rows + 1, columns + 1], last, max, to, stride),
        (_, 8) => both::<S, 8>(cosine::<8>, &mut room.d, [rows + 1, columns + 1], last, max, to, stride),
        (_, 16) => both::<S, 16>(cosine::<16>, &mut room.d, [rows + 1, columns + 1], last, max, to, stride),
        _ => both::<S, 32>(cosine::<32>, &mut room.d, [rows + 1, columns + 1], last, max, to, stride),
    }
}

type Lines<const N: usize> = [[i32; N]; N];

/// Columns, then rows (clause 8.6.4.1). `used`: rows and columns of the block that hold values.
fn both<S: Sample, const N: usize>(
    one: fn(&Lines<N>, usize, &mut Lines<N>),
    d: &mut [i32; 1024],
    used: [usize; 2],
    last: u32,
    max: i32,
    to: &mut [S],
    stride: usize,
) {
    let mut a = [[0; N]; N];
    for (line, row) in a.iter_mut().zip(d.chunks_exact_mut(N)).take(used[0]) {
        line.copy_from_slice(row);
        row.fill(0);
    }
    let mut e = [[0; N]; N];
    one(&a, used[0], &mut e);
    // The rows of what comes out become the lines of the second pass.
    for (y, line) in e.iter().enumerate() {
        for (x, v) in line.iter().enumerate() {
            a[x][y] = ((v + 64) >> 7).clamp(-32768, 32767);
        }
    }
    one(&a, used[1], &mut e);
    let round = 1 << (last - 1);
    for (y, row) in to.chunks_mut(stride).take(N).enumerate() {
        for (x, s) in row[..N].iter_mut().enumerate() {
            *s = S::put((s.get() + ((e[x][y] + round) >> last)).clamp(0, max));
        }
    }
}

/// Transforms every column of `a`; only the first `used` lines are not zero.
fn sine(a: &Lines<4>, _: usize, out: &mut Lines<4>) {
    for (i, out) in out.iter_mut().enumerate() {
        for (x, v) in out.iter_mut().enumerate() {
            *v = (0..4).map(|k| SINE[k][i] * a[k][x]).sum();
        }
    }
}

/// The same with the cosine transform. Even frequencies are the transform of half the size, and the
/// second half of the samples mirrors the first.
fn cosine<const N: usize>(a: &Lines<N>, used: usize, out: &mut Lines<N>) {
    *out = [[0; N]; N];
    let add = |out: &mut [i32; N], line: &[i32; N], m: i32| out.iter_mut().zip(line).for_each(|(o, v)| *o += m * v);
    // The mean and the middle frequency.
    out[0] = a[0].map(|v| 64 * v);
    let mut size = 1;
    while size < N {
        // `out[..size]` holds the transform of the frequencies that are multiples of `N / size`.
        let step = N / size / 2;
        let mut odd = [[0; N]; 16];
        for k in (step..used).step_by(2 * step) {
            for (i, o) in odd[..size].iter_mut().enumerate() {
                add(o, &a[k], MATRIX[k * (32 / N)][i]);
            }
        }
        for i in 0..size {
            let (even, odd) = (out[i], &odd[i]);
            for x in 0..N {
                out[i][x] = even[x] + odd[x];
                out[2 * size - 1 - i][x] = even[x] - odd[x];
            }
        }
        size *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sums of clause 8.6.4.2 as they are written.
    fn plain(n: usize, sine: bool, x: &[i64]) -> Vec<i64> {
        let m = |k: usize, i: usize| {
            i64::from(if sine {
                SINE[k][i]
            } else if i < n / 2 {
                MATRIX[k * 32 / n][i]
            } else {
                MATRIX[k * 32 / n][n - 1 - i] * if k % 2 == 1 { -1 } else { 1 }
            })
        };
        (0..n).map(|i| (0..n).map(|k| m(k, i) * x[k]).sum()).collect()
    }

    #[test]
    fn transforms_are_the_sums_of_the_standard() {
        let mut seed = 7u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as i64
        };
        for round in 0..200 {
            let log = 2 + round % 4;
            let n = 1usize << log;
            let depth = if round % 8 < 4 { 8 } else { 10 };
            let how = if log == 2 && round % 3 == 0 { How::Sine } else { How::Cosine };
            let mut levels = Levels { n: 0, at: [0; 1024], value: [0; 1024] };
            let inside = 1 + random() as usize % n;
            let mut taken = vec![false; n * n];
            for _ in 0..1 + random() as usize % 40 {
                let at = random() as usize % inside * n + random() as usize % inside;
                if !std::mem::replace(&mut taken[at], true) {
                    levels.at[levels.n] = at as u16;
                    levels.value[levels.n] = if round % 5 == 0 { if random() % 2 == 0 { 32767 } else { -32768 } } else { (random() % 401 - 200) as i16 };
                    levels.n += 1;
                }
            }
            let qp = (random() % 64) as i32;
            // Literally: scaling, columns, rows.
            let shift = depth + log as i64 - 5;
            let mut d = vec![0i64; n * n];
            for (&at, &v) in levels.at[..levels.n].iter().zip(&levels.value) {
                let v = (i64::from(v) * 16 * (LEVEL_SCALE[qp as usize % 6] << (qp / 6)) + (1 << (shift - 1))) >> shift;
                d[usize::from(at)] = v.clamp(-32768, 32767);
            }
            let mut g = vec![0i64; n * n];
            for x in 0..n {
                let e = plain(n, how == How::Sine, &(0..n).map(|y| d[y * n + x]).collect::<Vec<_>>());
                (0..n).for_each(|y| g[y * n + x] = ((e[y] + 64) >> 7).clamp(-32768, 32767));
            }
            let mut want = vec![0u16; n * n];
            let before = 1 << (depth - 1);
            for y in 0..n {
                let r = plain(n, how == How::Sine, &g[y * n..][..n]);
                for x in 0..n {
                    let r = (r[x] + (1 << (19 - depth))) >> (20 - depth);
                    want[y * n + x] = (before + r).clamp(0, (1 << depth) - 1) as u16;
                }
            }
            let mut got = vec![before as u16; n * n];
            let mut room = Room::new();
            let b = Block { log: log as u32, how, qp, list: 0, depth: depth as u32 };
            add(&b, &levels, &Factors::new(None), &mut room, &mut got, n);
            assert!(got == want, "size {n}, round {round}");
            assert!(room.d == [0; 1024]);
        }
    }

    #[test]
    fn factors_spread_over_larger_blocks() {
        let mut s = Scaling::defaults();
        s.dc[2][1] = 99;
        let f = Factors::new(Some(&s)).0.unwrap();
        assert!(f[0].iter().all(|m| m[..] == [16; 16]));
        // The last value of the default list for blocks inside a picture is 115, and stands for 2x2 and 4x4 places.
        assert_eq!((f[1][0][63], f[2][1][0], f[2][1][1], f[2][0][0], f[2][0][14 * 16 + 14], f[3][0][28 * 32 + 28]), (115, 99, 16, 16, 115, 115));
    }
}
