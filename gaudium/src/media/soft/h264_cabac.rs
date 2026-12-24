//! The values of a slice in CABAC (ITU-T H.264, clause 9.3).

use super::arithmetic::{first_state, Coder};
use super::h264_reader::*;
use crate::media::native::h264_tables::CABAC;

/// Context of each scan position of an 8x8 block, for frame pictures (table 9-43).
#[rustfmt::skip]
const SIGNIFICANT_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7,
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12,
];
#[rustfmt::skip]
const LAST_8X8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// The first context of the coded, significant, last and size symbols of each kind of block. The
/// large luma block has no coded symbol.
const CONTEXTS: [[usize; 4]; 6] = [
    [85, 105, 166, 227],
    [89, 120, 181, 237],
    [93, 134, 195, 247],
    [97, 149, 210, 257],
    [101, 152, 213, 266],
    [0, 402, 417, 426],
];

pub(super) struct Cabac<'a> {
    /// The contexts are those of the start tables, so an index outside of them cannot be used at all.
    c: Coder<'a, 460>,
    depth: u32,
}

impl<'a> Cabac<'a> {
    pub fn new(data: &'a [u8], init: usize, qp: i32, depth: u32) -> Self {
        let table = &CABAC[init];
        let context = std::array::from_fn(|i| first_state(i32::from(table[2 * i]), i32::from(table[2 * i + 1]), qp));
        Self { c: Coder::new(data, context), depth }
    }

    /// Type of an intra macroblock (table 7-11). `at` are the contexts of the symbols: not a block
    /// type, all luma, chroma, all chroma, and the two of the mode.
    fn intra(&mut self, grey: bool, at: [usize; 6]) -> Check<Type> {
        if !self.c.bit(at[0]) {
            return Ok(Type::Intra(Intra::Blocks));
        }
        if self.c.end() {
            return Ok(Type::Intra(Intra::Raw));
        }
        let mut pattern = if self.c.bit(at[1]) { 15 } else { 0 };
        if self.c.bit(at[2]) {
            pattern |= if self.c.bit(at[3]) { 32 } else { 16 };
        }
        if grey && pattern > 15 {
            return Err("chroma in a grey picture");
        }
        let mode = u8::from(self.c.bit(at[4])) << 1 | u8::from(self.c.bit(at[5]));
        Ok(Type::Intra(Intra::Whole { mode, pattern }))
    }
}

impl Code for Cabac<'_> {
    const COUNTS: bool = false;

    fn skipped(&mut self, b: bool, near: usize) -> Check<bool> {
        Ok(self.c.bit(if b { 24 } else { 11 } + near))
    }

    fn kind(&mut self, slice: u32, grey: bool, near: usize) -> Check<Type> {
        if slice == 2 {
            return self.intra(grey, [3 + near, 6, 7, 8, 9, 10]);
        }
        if slice == 0 {
            if self.c.bit(14) {
                return self.intra(grey, [17, 18, 19, 19, 20, 20]);
            }
            return Ok(if self.c.bit(15) {
                Type::Halves { rows: self.c.bit(17), lists: [1, 1] }
            } else if self.c.bit(16) {
                Type::Quarters { first: false }
            } else {
                Type::One { lists: 1 }
            });
        }
        if !self.c.bit(27 + near) {
            return Ok(Type::Direct);
        }
        if !self.c.bit(30) {
            return Ok(b_type(1 + usize::from(self.c.bit(32))));
        }
        let mut v = usize::from(self.c.bit(31));
        for _ in 0..3 {
            v = v << 1 | usize::from(self.c.bit(32));
        }
        Ok(b_type(match v {
            0..=7 => v + 3,
            13 => return self.intra(grey, [32, 33, 34, 34, 35, 35]),
            14 => 11,
            15 => 22,
            _ => (v << 1 | usize::from(self.c.bit(32))) - 4,
        }))
    }

    fn quarter(&mut self, b: bool) -> Check<Quarter> {
        if !b {
            return Ok(P_QUARTERS[if self.c.bit(21) {
                0
            } else if !self.c.bit(22) {
                1
            } else if self.c.bit(23) {
                2
            } else {
                3
            }]);
        }
        if !self.c.bit(36) {
            return Ok(B_QUARTERS[0]);
        }
        if !self.c.bit(37) {
            return Ok(B_QUARTERS[1 + usize::from(self.c.bit(39))]);
        }
        let mut v = 3;
        if self.c.bit(38) {
            if self.c.bit(39) {
                return Ok(B_QUARTERS[11 + usize::from(self.c.bit(39))]);
            }
            v = 7;
        }
        v += usize::from(self.c.bit(39)) << 1;
        Ok(B_QUARTERS[v + usize::from(self.c.bit(39))])
    }

    fn large(&mut self, near: usize) -> Check<bool> {
        Ok(self.c.bit(399 + near))
    }

    fn mode(&mut self) -> Check<Option<u8>> {
        Ok(if self.c.bit(68) { None } else { Some((0..3).fold(0, |v, i| v | u8::from(self.c.bit(69)) << i)) })
    }

    fn chroma_mode(&mut self, near: usize) -> Check<u8> {
        Ok(if !self.c.bit(64 + near) {
            0
        } else if !self.c.bit(67) {
            1
        } else {
            2 + u8::from(self.c.bit(67))
        })
    }

    fn reference(&mut self, near: usize, count: u32) -> Check<u32> {
        let mut context = 54 + near;
        let mut v = 0;
        while v < count && self.c.bit(context) {
            v += 1;
            context = if v == 1 { 58 } else { 59 };
        }
        Ok(v)
    }

    fn difference(&mut self, axis: usize, near: u8) -> Check<i32> {
        let base = [40, 47][axis];
        let first = match near {
            0..=2 => 0,
            3..=32 => 1,
            _ => 2,
        };
        if !self.c.bit(base + first) {
            return Ok(0);
        }
        let mut v = 1;
        while v < 9 && self.c.bit(base + 2 + (v as usize).min(4)) {
            v += 1;
        }
        if v == 9 {
            v += self.c.golomb(3)?;
        }
        Ok(if self.c.bypass() { -(v as i32) } else { v as i32 })
    }

    fn pattern(&mut self, _: bool, grey: bool, [left, above]: [Option<u8>; 2]) -> Check<u8> {
        let mut m = 0;
        for b in 0..4 {
            let (x, y) = (b % 2, b / 2);
            let beside = if x > 0 { m >> (b - 1) & 1 == 0 } else { left.is_some_and(|m| m >> (2 * y + 1) & 1 == 0) };
            let over = if y > 0 { m >> (b - 2) & 1 == 0 } else { above.is_some_and(|m| m >> (2 + x) & 1 == 0) };
            m |= u8::from(self.c.bit(73 + usize::from(beside) + 2 * usize::from(over))) << b;
        }
        if grey {
            return Ok(m);
        }
        let near = |least: u8| {
            let f = |m: Option<u8>| usize::from(m.is_some_and(|m| m >> 4 >= least));
            f(left) + 2 * f(above)
        };
        if self.c.bit(77 + near(1)) {
            m |= if self.c.bit(81 + near(2)) { 32 } else { 16 };
        }
        Ok(m)
    }

    fn qp_step(&mut self, again: bool) -> Check<i32> {
        let mut context = 60 + usize::from(again);
        let mut v = 0;
        while self.c.bit(context) {
            context = if v == 0 { 62 } else { 63 };
            v += 1;
            if v > 64 {
                return Err("a QP step is out of range");
            }
        }
        Ok(if v % 2 == 1 { (v + 1) / 2 } else { -(v / 2) })
    }

    /// They start at the next whole byte, and the coder starts again after them.
    fn raw(&mut self, depth: u32, samples: &mut [i32]) -> Check<()> {
        let from = self.c.position().div_ceil(8);
        let to = from + samples.len() * depth as usize / 8;
        if to >= self.c.data.len() {
            return Err("a slice ends early");
        }
        raw_samples(&self.c.data[from..to], depth, samples);
        self.c.start(to);
        Ok(())
    }

    /// Clause 7.3.5.3.3.
    fn block(&mut self, kind: usize, near: [Option<u8>; 2], intra: bool, scan: &[u8], to: &mut [i32]) -> Check<u8> {
        let [coded, significant, last, size] = CONTEXTS[kind];
        if kind != LUMA_8X8 {
            let [left, above] = near.map(|n| n.map_or(intra, |n| n > 0));
            if !self.c.bit(coded + usize::from(left) + 2 * usize::from(above)) {
                return Ok(0);
            }
        }
        let mut places = [0u8; 64];
        let mut n = 0;
        let mut open = true;
        let end = LENGTH[kind] - 1;
        for i in 0..end {
            let (a, b) = match kind {
                LUMA_8X8 => (usize::from(SIGNIFICANT_8X8[i]), usize::from(LAST_8X8[i])),
                _ => (i, i),
            };
            if self.c.bit(significant + a) {
                places[n] = i as u8;
                n += 1;
                if self.c.bit(last + b) {
                    open = false;
                    break;
                }
            }
        }
        // Without a last one, the one at the end is there.
        if open {
            places[n] = end as u8;
            n += 1;
        }
        let (mut ones, mut larger) = (0, 0);
        for &place in places[..n].iter().rev() {
            let first = if larger > 0 { 0 } else { (1 + ones).min(4) };
            let mut v = 1;
            if !self.c.bit(size + first) {
                ones += 1;
            } else {
                let next = size + 5 + larger.min(4 - usize::from(kind == CHROMA_DC));
                larger += 1;
                v = 2;
                while v < 15 && self.c.bit(next) {
                    v += 1;
                }
                if v == 15 {
                    v += self.c.golomb(0)?;
                }
                if v >= too_large(self.depth) {
                    return Err("a coefficient is out of range");
                }
            }
            to[usize::from(scan[usize::from(place)])] = if self.c.bypass() { -(v as i32) } else { v as i32 };
        }
        Ok(n as u8)
    }

    fn end(&mut self) -> Check<bool> {
        if !self.c.inside() {
            return Err("a slice ends early");
        }
        if !self.c.end() {
            return Ok(false);
        }
        // The last bit that was read is the stop bit. The rest of its byte should be zero, but a common
        // encoder leaves a bit there. Bytes after it must be zero.
        let last = self.c.position() - 1;
        let tail = self.c.data.get(last / 8..).filter(|t| !t.is_empty()).ok_or("a slice ends early")?;
        if tail[0] >> (7 - last % 8) & 1 == 0 || tail[1..].iter().any(|&b| b != 0) {
            return Err("a slice does not end where its data ends");
        }
        Ok(true)
    }
}
