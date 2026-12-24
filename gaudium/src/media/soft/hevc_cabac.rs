//! The values of a slice in HEVC (ITU-T H.265, clauses 7.3.8 and 9.3).

use super::arithmetic::{first_state, Coder};
use super::hevc_residual::Levels;

pub(super) type Read<T> = Result<T, &'static str>;

// Where the contexts of each value begin.
const SAO_MERGE: usize = 0;
const SAO_TYPE: usize = 1;
const SPLIT: usize = 2;
const BYPASS: usize = 5;
const SKIP: usize = 6;
const MODE: usize = 9;
const PART: usize = 10;
const LIKELY_MODE: usize = 14;
const CHROMA_MODE: usize = 15;
const ROOT: usize = 16;
const MERGE: usize = 17;
const MERGE_INDEX: usize = 18;
const DIRECTION: usize = 19;
const REFERENCE: usize = 24;
const PREDICTOR: usize = 26;
const SPLIT_TRANSFORM: usize = 27;
const CODED_LUMA: usize = 30;
const CODED_CHROMA: usize = 32;
const VECTOR: usize = 36;
const QP: usize = 38;
const NO_TRANSFORM: usize = 40;
const LAST: usize = 42;
const PART_CODED: usize = 78;
const SIGNIFICANT: usize = 82;
const ABOVE_ONE: usize = 124;
const ABOVE_TWO: usize = 148;
const ALL: usize = 154;

/// The start values (tables 9-5 to 9-31) in that order, for slices of type I, P and B. What a slice of
/// type I does not have is 154 there.
#[rustfmt::skip]
const START: [[u8; ALL]; 3] = [
    [
        153, 200, 139, 141, 157, 154, 154, 154, 154, 154, 184, 154, 154, 154, 184, 63, 154, 154, 154,
        154, 154, 154, 154, 154, 154, 154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154, 154, 154, 154, 154, 139, 139,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        91, 171, 134, 141,
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
        138, 153, 136, 167, 152, 152,
    ],
    [
        153, 185, 107, 139, 126, 154, 197, 185, 201, 149, 154, 139, 154, 154, 154, 152, 79, 110, 122,
        95, 79, 63, 31, 31, 153, 153, 168, 124, 138, 94, 153, 111, 149, 107, 167, 154, 140, 198, 154, 154, 139, 139,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        121, 140, 61, 154,
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
        107, 167, 91, 122, 107, 167,
    ],
    [
        153, 160, 107, 139, 126, 154, 197, 185, 201, 134, 154, 139, 154, 154, 183, 152, 79, 154, 137,
        95, 79, 63, 31, 31, 153, 153, 168, 224, 167, 122, 153, 111, 149, 92, 167, 154, 169, 198, 154, 154, 139, 139,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        121, 140, 61, 154,
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
        107, 167, 91, 107, 107, 167,
    ],
];

pub(super) type Contexts = [u8; ALL];

/// The contexts at the start of a slice (clause 9.3.2.2). `kind`: 0 for I, 1 and 2 for the other two
/// tables.
pub(super) fn contexts(kind: usize, qp: i32) -> Contexts {
    START[kind].map(|v| first_state(i32::from(v >> 4) * 5 - 45, (i32::from(v & 15) << 3) - 16, qp))
}

/// How a coding block is split into prediction blocks (table 7-10, in its order).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Split {
    Whole,
    Halves { across: bool },
    Quarters,
    /// A quarter and three quarters. `across`: one above the other; `small_first`: the quarter first.
    Uneven { across: bool, small_first: bool },
}

/// Sample offsets of one plane of a coding tree block (clause 7.4.9.3).
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub(super) enum Offsets {
    #[default]
    None,
    Band { first: u8, by: [i16; 4] },
    Edge { class: u8, by: [i16; 4] },
}

/// What the values of a transform block depend on.
pub(super) struct Rules {
    pub log: u32,
    pub chroma: bool,
    /// Up-right, horizontal or vertical.
    pub scan: usize,
    pub bypass: bool,
    pub may_skip: bool,
    pub hiding: bool,
}

/// Places of a scan of up to 8x8 fields (clauses 6.5.3 to 6.5.5): row times 8 plus column.
type Scan = [u8; 64];

struct Scans {
    /// For sides of 1, 2, 4 and 8 fields: up-right, horizontal, vertical.
    order: [[Scan; 3]; 4],
    /// The number of each place in the same scans.
    number: [[Scan; 3]; 4],
}

static SCANS: Scans = {
    let mut s = Scans { order: [[[0; 64]; 3]; 4], number: [[[0; 64]; 3]; 4] };
    let mut log = 0;
    while log < 4 {
        let n = 1usize << log;
        // Up-right: along the diagonals, from the lower left.
        let (mut x, mut y, mut i) = (0, 0, 0);
        while i < n * n {
            let places = [8 * y + x, 8 * (i / n) + i % n, 8 * (i % n) + i / n];
            let mut k = 0;
            while k < 3 {
                s.order[log][k][i] = places[k] as u8;
                s.number[log][k][places[k]] = i as u8;
                k += 1;
            }
            i += 1;
            // The next place of the diagonal, or the start of the next one, inside the block.
            loop {
                if y == 0 {
                    (x, y) = (0, x + 1);
                } else {
                    (x, y) = (x + 1, y - 1);
                }
                if x < n && y < n || i == n * n {
                    break;
                }
            }
        }
        log += 1;
    }
    s
};

/// `sigCtx` of a place in a 4x4 part before the offsets of the block (equations 9-45 to 9-48), by which
/// parts to the right (1) and below (2) are coded.
const NEAR: [[u8; 16]; 4] = {
    let mut t = [[2; 16]; 4];
    let mut i = 0;
    while i < 16 {
        let (x, y) = (i % 4, i / 4);
        t[0][i] = if x + y == 0 { 2 } else if x + y < 3 { 1 } else { 0 };
        t[1][i] = if y == 0 { 2 } else if y == 1 { 1 } else { 0 };
        t[2][i] = if x == 0 { 2 } else if x == 1 { 1 } else { 0 };
        i += 1;
    }
    t
};
/// The same for a block of 4x4 (table 9-50).
const SMALL: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

pub(super) struct Cabac<'a> {
    c: Coder<'a, ALL>,
}

impl<'a> Cabac<'a> {
    pub fn new(data: &'a [u8], contexts: Contexts) -> Self {
        Self { c: Coder::new(data, contexts) }
    }

    /// Whether everything read so far was there.
    pub fn inside(&self) -> bool {
        self.c.inside()
    }

    pub fn contexts(&self) -> Contexts {
        self.c.context
    }

    /// Starts the next part of the slice, at the next whole byte.
    pub fn restart(&mut self, contexts: Contexts) {
        self.c.start(self.c.position().div_ceil(8));
        self.c.context = contexts;
    }

    /// The end of a slice segment, or of one of its parts.
    pub fn end(&mut self) -> bool {
        self.c.end()
    }

    /// Whether the samples follow as they are.
    pub fn raw(&mut self) -> bool {
        self.c.end()
    }

    /// `n` samples of `bits` bits for each of `counts`, put one after the other.
    pub fn raw_samples(&mut self, counts: &[(usize, u32)], mut put: impl FnMut(u16)) {
        let mut at = 8 * self.c.position().div_ceil(8);
        for &(n, bits) in counts {
            for _ in 0..n {
                put((at..at + bits as usize).fold(0, |v, i| v << 1 | u16::from(self.c.raw_bit(i))));
                at += bits as usize;
            }
        }
        self.c.start(at.div_ceil(8));
    }

    /// Ones up to a zero, at most `most`.
    fn unary(&mut self, most: u32, mut bit: impl FnMut(&mut Coder<'a, ALL>, u32) -> bool) -> u32 {
        let mut n = 0;
        while n < most && bit(&mut self.c, n) {
            n += 1;
        }
        n
    }

    pub fn sao_merge(&mut self) -> bool {
        self.c.bit(SAO_MERGE)
    }

    /// The offsets of luma, or of both chroma planes, which share type and class.
    pub fn sao<const N: usize>(&mut self, depth: u32) -> [Offsets; N] {
        let mut out = [Offsets::None; N];
        if !self.c.bit(SAO_TYPE) {
            return out;
        }
        let edge = self.c.bypass();
        let mut class = 0;
        for (i, o) in out.iter_mut().enumerate() {
            let mut by = [0; 4];
            for v in &mut by {
                *v = self.unary((1 << (depth.min(10) - 5)) - 1, |c, _| c.bypass()) as i16;
            }
            if edge {
                (by[2], by[3]) = (-by[2], -by[3]);
                if i == 0 {
                    class = self.c.bits(2) as u8;
                }
                *o = Offsets::Edge { class, by };
            } else {
                for v in by.iter_mut().filter(|v| **v != 0) {
                    if self.c.bypass() {
                        *v = -*v;
                    }
                }
                *o = Offsets::Band { first: self.c.bits(5) as u8, by };
            }
        }
        out
    }

    /// `deeper`: how many of the two neighbours are split further.
    pub fn split(&mut self, deeper: usize) -> bool {
        self.c.bit(SPLIT + deeper)
    }

    pub fn bypass_block(&mut self) -> bool {
        self.c.bit(BYPASS)
    }

    pub fn skipped(&mut self, near: usize) -> bool {
        self.c.bit(SKIP + near)
    }

    pub fn intra(&mut self) -> bool {
        self.c.bit(MODE)
    }

    /// Whether an intra block of the smallest size is one prediction block.
    pub fn undivided(&mut self) -> bool {
        self.c.bit(PART)
    }

    /// Tables 9-45 and 9-48. `smallest`: the smallest coding block; `log`: its size.
    pub fn parts(&mut self, smallest: bool, log: u32, uneven: bool) -> Split {
        if self.c.bit(PART) {
            return Split::Whole;
        }
        let across = self.c.bit(PART + 1);
        if smallest {
            if across || log == 3 || self.c.bit(PART + 2) {
                return Split::Halves { across };
            }
            return Split::Quarters;
        }
        if !uneven || self.c.bit(PART + 3) {
            return Split::Halves { across };
        }
        Split::Uneven { across, small_first: !self.c.bypass() }
    }

    pub fn likely_mode(&mut self) -> bool {
        self.c.bit(LIKELY_MODE)
    }

    pub fn likely_index(&mut self) -> usize {
        self.unary(2, |c, _| c.bypass()) as usize
    }

    pub fn other_mode(&mut self) -> u8 {
        self.c.bits(5) as u8
    }

    /// 4 is the mode of luma.
    pub fn chroma_mode(&mut self) -> usize {
        if self.c.bit(CHROMA_MODE) { self.c.bits(2) as usize } else { 4 }
    }

    pub fn any_residual(&mut self) -> bool {
        self.c.bit(ROOT)
    }

    pub fn merged(&mut self) -> bool {
        self.c.bit(MERGE)
    }

    pub fn merge_index(&mut self, candidates: u32) -> usize {
        self.unary(candidates - 1, |c, i| if i == 0 { c.bit(MERGE_INDEX) } else { c.bypass() }) as usize
    }

    /// Whether a block uses list 0 and list 1.
    pub fn direction(&mut self, small: bool, depth: usize) -> [bool; 2] {
        if !small && self.c.bit(DIRECTION + depth) {
            return [true; 2];
        }
        let second = self.c.bit(DIRECTION + 4);
        [!second, second]
    }

    pub fn reference(&mut self, count: usize) -> usize {
        self.unary(count as u32 - 1, |c, i| if i < 2 { c.bit(REFERENCE + i as usize) } else { c.bypass() }) as usize
    }

    pub fn predictor(&mut self) -> usize {
        usize::from(self.c.bit(PREDICTOR))
    }

    /// Clause 7.3.8.9.
    pub fn difference(&mut self) -> Read<[i32; 2]> {
        let some = [self.c.bit(VECTOR), self.c.bit(VECTOR)];
        let more = some.map(|s| s && self.c.bit(VECTOR + 1));
        let mut d = [0; 2];
        for i in 0..2 {
            if some[i] {
                let v = if more[i] { 2 + self.c.golomb(1)? as i32 } else { 1 };
                d[i] = if self.c.bypass() { -v } else { v };
            }
        }
        Ok(d)
    }

    pub fn split_transform(&mut self, log: u32) -> bool {
        self.c.bit(SPLIT_TRANSFORM + 5 - log as usize)
    }

    pub fn coded_luma(&mut self, depth: usize) -> bool {
        self.c.bit(CODED_LUMA + usize::from(depth == 0))
    }

    pub fn coded_chroma(&mut self, depth: usize) -> bool {
        self.c.bit(CODED_CHROMA + depth)
    }

    /// Clause 9.3.3.10.
    pub fn qp_delta(&mut self) -> Read<i32> {
        let mut v = self.unary(5, |c, i| c.bit(QP + usize::from(i > 0)));
        if v == 5 {
            v += self.c.golomb(0)?;
        }
        if v > 100 {
            return Err("a quantisation parameter is out of range");
        }
        Ok(if v > 0 && self.c.bypass() { -(v as i32) } else { v as i32 })
    }

    /// Reads a transform block (clause 7.3.8.11) into `out`. Returns whether it has no transform.
    // TODO(rusty-bends-overhaul): every place that goes into `out` is inside the block, and none comes twice.
    pub fn residual(&mut self, r: &Rules, out: &mut Levels) -> Read<bool> {
        let chroma = usize::from(r.chroma);
        let skip = r.may_skip && !r.bypass && self.c.bit(NO_TRANSFORM + chroma);
        out.n = 0;
        // The last value that is not zero.
        let (offset, shift) = if r.chroma { (15, r.log - 2) } else { (3 * (r.log - 2) + ((r.log - 1) >> 2), (r.log + 1) >> 2) };
        let mut last = [0; 2];
        for (i, l) in last.iter_mut().enumerate() {
            let first = LAST + 18 * i + offset as usize;
            *l = self.unary(2 * r.log - 1, |c, n| c.bit(first + (n >> shift) as usize)) as usize;
        }
        for l in &mut last {
            if *l > 3 {
                let bits = (*l as u32 >> 1) - 1;
                *l = ((2 + (*l & 1)) << bits) + self.c.bits(bits) as usize;
            }
        }
        let [mut x, mut y] = last;
        if r.scan == 2 {
            (x, y) = (y, x);
        }
        let parts = 1usize << (r.log - 2);
        let outer = &SCANS.order[r.log as usize - 2][r.scan];
        let inner = &SCANS.order[2][r.scan];
        let last_part = usize::from(SCANS.number[r.log as usize - 2][r.scan][8 * (y / 4) + x / 4]);
        let last_place = usize::from(SCANS.number[2][r.scan][8 * (y % 4) + x % 4]);
        // Which parts are coded, with a rim to the right and below that is not.
        let mut coded = [[false; 9]; 9];
        let mut ones = 1;
        for part in (0..=last_part).rev() {
            let (px, py) = (usize::from(outer[part]) % 8, usize::from(outer[part]) / 8);
            let near = usize::from(coded[py][px + 1]) | usize::from(coded[py + 1][px]) << 1;
            let (first, end) = (part == 0, part == last_part);
            let has = first || end || self.c.bit(PART_CODED + 2 * chroma + usize::from(near > 0));
            debug_assert!(px < parts && py < parts);
            coded[py][px] = has;
            if !has {
                continue;
            }
            // Which places are not zero, last one first.
            let mut places = [0u8; 16];
            let mut n = 0;
            let mut from = 16;
            if end {
                (places[0], n, from) = (last_place as u8, 1, last_place);
            }
            let base = if r.log == 2 {
                0
            } else if r.chroma {
                if r.log == 3 { 9 } else { 12 }
            } else {
                (if part > 0 { 3 } else { 0 }) + if r.log == 3 { if r.scan == 0 { 9 } else { 15 } } else { 21 }
            };
            let table = if r.log == 2 { &SMALL } else { &NEAR[near] };
            let base = SIGNIFICANT + 27 * chroma + base;
            for i in (1..from).rev() {
                let p = usize::from(inner[i]);
                if self.c.bit(base + usize::from(table[p / 8 * 4 + p % 8])) {
                    places[n] = i as u8;
                    n += 1;
                }
            }
            if from > 0 {
                // The first place is known to be there when nothing else is.
                let known = !first && !end && n == 0;
                let context = if first { SIGNIFICANT + 27 * chroma } else { base + usize::from(table[0]) };
                if known || self.c.bit(context) {
                    places[n] = 0;
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            // How large they are.
            let mut set = if first || r.chroma { 0 } else { 2 };
            if part != last_part && ones == 0 {
                set += 1;
            }
            ones = 1;
            let mut value = [1i32; 16];
            let mut above = None;
            for (i, v) in value.iter_mut().enumerate().take(n.min(8)) {
                if self.c.bit(ABOVE_ONE + 16 * chroma + 4 * set + ones.min(3)) {
                    *v = 2;
                    above = above.or(Some(i));
                    ones = 0;
                } else if ones > 0 {
                    ones += 1;
                }
            }
            if let Some(i) = above {
                value[i] += i32::from(self.c.bit(ABOVE_TWO + 4 * chroma + set));
            }
            let hidden = r.hiding && !r.bypass && places[0] - places[n - 1] > 3;
            let signs = n - usize::from(hidden);
            let sign = self.c.bits(signs as u32) << (16 - signs);
            let (mut rice, mut sum) = (0, 0);
            for i in 0..n {
                let full = if i >= 8 { 1 } else if above.is_none_or(|a| a == i) { 3 } else { 2 };
                // (without a value above one, none of the first eight can go on)
                if value[i] == full {
                    value[i] += self.remaining(rice)?;
                    if value[i] > 3 << rice {
                        rice = (rice + 1).min(4);
                    }
                }
                sum += value[i];
                let negative = if hidden && i == n - 1 { sum % 2 == 1 } else { sign >> (15 - i) & 1 == 1 };
                let v = if negative { -value[i] } else { value[i] };
                let p = usize::from(SCANS.order[2][r.scan][usize::from(places[i])]);
                out.at[out.n] = ((4 * py + p / 8) << r.log | (4 * px + p % 8)) as u16;
                out.value[out.n] = v.clamp(-32768, 32767) as i16;
                out.n += 1;
            }
        }
        Ok(skip)
    }

    /// Clause 9.3.3.11.
    fn remaining(&mut self, rice: u32) -> Read<i32> {
        let prefix = self.unary(4, |c, _| c.bypass());
        Ok(if prefix < 4 { (prefix << rice) + self.c.bits(rice) } else { (4 << rice) + self.c.golomb(rice + 1)? } as i32)
    }
}
