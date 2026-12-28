//! What the firmware observes: the summary of the radar, the products of the probes, and the values that are not finite.
use super::*;

/// The shape of the radar's data.
#[derive(Clone, Debug)]
pub struct RadarShape {
    /// Kv heads, and elements of one head's row.
    pub nkv: usize,
    pub dh: usize,
    /// Bytes of an element of the queries, and of the keys unless they are `packed`.
    pub elem: usize,
    /// Query heads per kv head.
    pub gq: usize,
    /// The BF16 exponent base, and each head's product exponent.
    pub k_base: i32,
    pub hx: Vec<i32>,
    /// The value of each one-byte code; of packed keys, the place of each channel of a group of 256
    /// in a row of codes; unused for two-byte elements.
    pub lut: Vec<i32>,
    /// Positions one summary may hold.
    pub pos: u64,
    /// The keys are packed 8-bit rows (`dh` signed codes and one BF16 step, element = code x step);
    /// the queries are BF16.
    pub packed: bool,
}

/// A run of one kv head's key elements in device memory: the bytes from channel `chan` of a row on
/// (of packed rows: from byte `chan` on), and of packed rows the step of every row they touch.
#[derive(Clone, Copy, Debug)]
pub struct KeyRun<'a> {
    pub head: usize,
    pub chan: usize,
    pub bytes: &'a [u8],
    pub steps: &'a [u8],
}

/// One chunk's summary: per head `dh` signed bytes and the exponent they share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub row: Vec<i8>,
    pub exps: Vec<u8>,
}

impl RadarShape {
    /// Bytes of one summary row in the summary buffer.
    pub fn row_bytes(&self) -> u64 {
        v::rd_row_bytes(self.nkv as u64, self.dh as u64, fw::EXP_PAD)
    }

    /// Bits the elements are decoded coarser, so that the sum of `pos` of them fits: one for
    /// every doubling of `fw::DEF_CHUNK_POS` positions.
    // TODO(rusty-bends-overhaul): for every pos up to MAX_CHUNK_POS, pos elements of at most
    // 2^(8 + ACC_MAX_SHIFT - coarse), and 2^7 steps of 2^(8 + STEP_MAX_SHIFT - coarse), sum to at
    // most 2^30.
    pub(super) fn coarse(&self) -> i32 {
        (0..).find(|&c| fw::DEF_CHUNK_POS << c >= self.pos).unwrap_or(0)
    }

    pub(super) fn value(&self, bytes: &[u8], i: usize) -> (i32, bool) {
        let c = self.coarse();
        if self.elem == 2 {
            dec16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]), self.k_base + c, fw::ACC_MAX_SHIFT - c)
        } else {
            (round_shift(self.lut[bytes[i] as usize], c as u32, (1 << 20) - 1), false)
        }
    }

    /// Where channel `i` of a head's row stands in a summary.
    pub(super) fn place(&self, i: usize) -> usize {
        if self.packed {
            (i & !255) + self.lut[i & 255] as usize
        } else {
            i
        }
    }

    /// The summary of one chunk from its runs of keys, and how many elements (of packed keys: rows'
    /// steps) saturated.
    pub fn summarise(&self, runs: &[KeyRun]) -> (Summary, u32) {
        let mut acc = vec![0i32; self.nkv * self.dh];
        let mut sat = 0;
        for r in runs {
            let acc = &mut acc[r.head * self.dh..(r.head + 1) * self.dh];
            if self.packed {
                let c = self.coarse();
                let steps: Vec<i32> = r
                    .steps
                    .chunks(2)
                    .map(|s| {
                        let (x, over) = dec16(u16::from_le_bytes([s[0], s[1]]), self.k_base + c, fw::STEP_MAX_SHIFT - c);
                        sat += u32::from(over);
                        x
                    })
                    .collect();
                for (i, &b) in r.bytes.iter().enumerate() {
                    let at = r.chan + i;
                    acc[at % self.dh] += i32::from(b as i8) * steps[at / self.dh];
                }
                continue;
            }
            for i in 0..r.bytes.len() / self.elem {
                let (x, s) = self.value(r.bytes, i);
                acc[(r.chan + i) % self.dh] += x;
                sat += u32::from(s);
            }
        }
        let mut row = Vec::with_capacity(acc.len());
        let mut exps = Vec::with_capacity(self.nkv);
        for a in acc.chunks(self.dh) {
            let mag = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            let ex = drop_bits(mag, 7);
            exps.push(ex as u8);
            row.extend(a.iter().map(|&x| round_shift(x, ex, fw::S8_LIMIT) as i8));
        }
        (Summary { row, exps }, sat)
    }

    /// The scores of the first `chunks.len()` chunks for the step rows `rows` of a query block
    /// of `trows` rows per query head (`None`: a chunk without a summary, scored
    /// `i32::MIN`), the exponent the scores share, and how many elements saturated.
    pub fn score(
        &self,
        qb: &[u8],
        trows: usize,
        rows: &[usize],
        chunks: &[Option<&Summary>],
    ) -> (Vec<i32>, i32, u32) {
        let mut acc = vec![0i32; self.nkv * self.dh];
        let mut sat = 0;
        for g in 0..self.nkv {
            for hl in 0..self.gq {
                for &t in rows {
                    let qrow = v::rd_q_row(g as u64, hl as u64, t as u64, self.gq as u64, trows as u64) as usize;
                    let at = qrow * self.dh * self.elem;
                    let bytes = &qb[at..at + self.dh * self.elem];
                    for i in 0..self.dh {
                        let (x, s) = self.value(bytes, i);
                        acc[g * self.dh + i] += x;
                        sat += u32::from(s);
                    }
                }
            }
        }
        let mut q12 = Vec::with_capacity(acc.len());
        let mut qex = Vec::with_capacity(self.nkv);
        for a in acc.chunks(self.dh) {
            let mag = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            let ex = drop_bits(mag, 11);
            qex.push(ex as i32);
            // in the order the summaries have their channels in
            let from = q12.len();
            q12.resize(from + self.dh, 0);
            for (i, &x) in a.iter().enumerate() {
                q12[from + self.place(i)] = round_shift(x, ex, fw::X_LIMIT);
            }
        }
        let term_exp = |s: &Summary, g: usize| i32::from(s.exps[g]) + qex[g] + self.hx[g];
        let gmax = chunks
            .iter()
            .flatten()
            .flat_map(|s| (0..self.nkv).map(move |g| (s, g)))
            .map(|(s, g)| term_exp(s, g))
            .max()
            .unwrap_or(-0x7fff_ffff);
        let scores = chunks
            .iter()
            .map(|c| match c {
                None => i32::MIN,
                Some(s) => {
                    let mut sum = 0i32;
                    for g in 0..self.nkv {
                        let d: i32 = (0..self.dh)
                            .map(|i| q12[g * self.dh + i] * i32::from(s.row[g * self.dh + i]))
                            .sum();
                        let sh = gmax - term_exp(s, g);
                        if sh < 31 {
                            sum += d >> sh;
                        }
                    }
                    sum
                }
            })
            .collect();
        (scores, gmax, sat)
    }
}

/// The products of every weight row with every hidden-state row: `out[row][probe]`, and how many
/// hidden elements saturated. `xrows` = BF16 rows of `hidden` elements; `weights` = `probes`
/// rows of `hidden` signed bytes.
pub fn probe_products(
    xrows: &[&[u8]],
    weights: &[i8],
    hidden: usize,
    x_base: i32,
) -> (Vec<Vec<i32>>, u32) {
    let probes = weights.len() / hidden;
    let mut sat = 0;
    let out = xrows
        .iter()
        .map(|x| {
            let x12: Vec<i32> = (0..hidden)
                .map(|i| {
                    let (val, s) = dec16(u16::from_le_bytes([x[2 * i], x[2 * i + 1]]), x_base, fw::X_MAX_SHIFT);
                    sat += u32::from(s);
                    val
                })
                .collect();
            (0..probes)
                .map(|p| {
                    let at = v::nc_row_off(p as u64, hidden as u64) as usize;
                    x12.iter()
                        .zip(&weights[at..at + hidden])
                        .fold(0i32, |a, (&x, &w)| a.wrapping_add(x * i32::from(w)))
                })
                .collect()
        })
        .collect();
    (out, sat)
}

/// The non-finite elements (exponent field all ones: an infinity or a NaN) of BF16 rows of
/// `elems` elements, in the order given: how many, and the first one's row (its place in `rows`),
/// element and bits.
pub fn nonfinite(rows: &[&[u8]], elems: usize) -> (u32, Option<(u32, u32, u16)>) {
    let mut bad = 0u32;
    let mut first = None;
    for (r, row) in rows.iter().enumerate() {
        for e in 0..elems {
            let x = u16::from_le_bytes([row[2 * e], row[2 * e + 1]]);
            if (x >> 7) & 0xff == 0xff {
                if bad == 0 {
                    first = Some((r as u32, e as u32, x));
                }
                bad += 1;
            }
        }
    }
    (bad, first)
}
