//! Reads every symbol of an H.264 CABAC slice, without making a picture, before a decoder core gets
//! it (ITU-T H.264, clauses 7.3.4, 7.3.5 and 9.3).
//!
//! A damaged CABAC slice can send a core to context memory that nothing has written since the card
//! was reset. The core reports an uncorrectable memory error, and the driver answers with a reset
//! of the whole card. A slice that passes here uses only contexts that the start tables fill.
//!
//! Frame pictures in 4:2:0 or grey only, which is all the parameter sets let through.

use std::time::Instant;

use super::h264_tables::CABAC;

/// What the slice data depends on.
#[derive(Clone, Debug)]
pub(super) struct Rules {
    pub width_mbs: usize,
    pub height_mbs: usize,
    pub depth: u32,
    pub grey: bool,
    pub direct_8x8: bool,
    pub transform_8x8: bool,
    pub const_intra: bool,
    /// When to give up.
    pub until: Instant,
}

/// What a slice header says about the slice data.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Start {
    /// 0 for P, 1 for B, 2 for I.
    pub kind: u32,
    pub refs: [u32; 2],
    pub init: usize,
    pub qp: i32,
    pub first_mb: usize,
}

type Check<T> = Result<T, &'static str>;

/// Range of the less probable symbol (table 9-44).
#[rustfmt::skip]
const LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// State after a less probable symbol (table 9-45).
#[rustfmt::skip]
const AFTER_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37,
    38, 38, 63,
];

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

/// Kinds of coefficient blocks, in the order of `ctxBlockCat`: coefficients, then the first context
/// of the coded, significant, last and size symbols. The large luma block has no coded symbol.
struct Kind {
    coefficients: usize,
    coded: usize,
    significant: usize,
    last: usize,
    size: usize,
}
const fn kind(coefficients: usize, coded: usize, significant: usize, last: usize, size: usize) -> Kind {
    Kind { coefficients, coded, significant, last, size }
}
const LUMA_DC: usize = 0;
const LUMA_AC: usize = 1;
const LUMA_4X4: usize = 2;
const CHROMA_DC: usize = 3;
const CHROMA_AC: usize = 4;
const LUMA_8X8: usize = 5;
const KINDS: [Kind; 6] = [
    kind(16, 85, 105, 166, 227),
    kind(15, 89, 120, 181, 237),
    kind(16, 93, 134, 195, 247),
    kind(4, 97, 149, 210, 257),
    kind(15, 101, 152, 213, 266),
    kind(64, 0, 402, 417, 426),
];

/// Column and row of the 4x4 luma blocks in coding order.
const BLOCK: [(usize, usize); 16] = [
    (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1),
    (0, 2), (1, 2), (0, 3), (1, 3), (2, 2), (3, 2), (2, 3), (3, 3),
];

/// The arithmetic decoder (clause 9.3.3.2). The contexts are those of the start tables, so an index
/// outside of them cannot be used at all.
struct Coder<'a> {
    data: &'a [u8],
    /// The next byte that is not in `value`.
    at: usize,
    /// The offset register, with `spare` bits below it that are not used yet.
    value: u64,
    spare: u32,
    range: u32,
    /// Probability state times two, plus the more probable symbol.
    context: [u8; 460],
}

impl<'a> Coder<'a> {
    fn new(data: &'a [u8], init: usize, qp: i32) -> Self {
        let table = &CABAC[init];
        let context = std::array::from_fn(|i| {
            let (m, n) = (i32::from(table[2 * i]), i32::from(table[2 * i + 1]));
            let pre = (((m * qp.clamp(0, 51)) >> 4) + n).clamp(1, 126);
            (if pre <= 63 { (63 - pre) << 1 } else { (pre - 64) << 1 | 1 }) as u8
        });
        let mut c = Self { data, at: 0, value: 0, spare: 0, range: 0, context };
        c.start(0);
        c
    }

    fn start(&mut self, at: usize) {
        (self.at, self.value, self.range) = (at, 0, 510);
        self.take(5);
        self.spare = 40 - 9;
    }

    /// Zeros stand in for what is past the end; [`Self::inside`] tells.
    fn take(&mut self, bytes: usize) {
        for _ in 0..bytes {
            self.value = self.value << 8 | u64::from(self.data.get(self.at).copied().unwrap_or(0));
            self.at += 1;
        }
    }

    /// One symbol uses at most 7 bits.
    #[inline]
    fn fill(&mut self) {
        if self.spare < 8 {
            self.take(4);
            self.spare += 32;
        }
    }

    /// Bits used so far.
    fn position(&self) -> usize {
        8 * self.at - self.spare as usize
    }

    fn inside(&self) -> bool {
        self.position() <= 8 * self.data.len()
    }

    #[inline]
    fn bit(&mut self, context: usize) -> bool {
        self.fill();
        let c = &mut self.context[context];
        let (state, likely) = (usize::from(*c >> 1), *c & 1);
        let low = u32::from(LPS[state][(self.range >> 6 & 3) as usize]);
        self.range -= low;
        let limit = u64::from(self.range) << self.spare;
        if self.value < limit {
            if state < 62 {
                *c += 2;
            }
            if self.range < 256 {
                self.range <<= 1;
                self.spare -= 1;
            }
            return likely == 1;
        }
        self.value -= limit;
        *c = AFTER_LPS[state] << 1 | if state == 0 { likely ^ 1 } else { likely };
        let shift = low.leading_zeros() - 23;
        self.range = low << shift;
        self.spare -= shift;
        likely == 0
    }

    #[inline]
    fn bypass(&mut self) -> bool {
        self.fill();
        self.spare -= 1;
        let limit = u64::from(self.range) << self.spare;
        let v = self.value >= limit;
        if v {
            self.value -= limit;
        }
        v
    }

    /// The symbol that ends a slice, or announces raw samples.
    fn end(&mut self) -> bool {
        self.fill();
        self.range -= 2;
        if self.value >= u64::from(self.range) << self.spare {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.spare -= 1;
        }
        false
    }

    /// Exp-Golomb code of order `k` without contexts, for values below 2^18.
    fn golomb(&mut self, mut k: u32) -> Check<u32> {
        let mut v = 0;
        while self.bypass() {
            v += 1 << k;
            k += 1;
            if k > 17 {
                return Err("a value is out of range");
            }
        }
        for i in (0..k).rev() {
            v += u32::from(self.bypass()) << i;
        }
        Ok(v)
    }
}

/// What later macroblocks ask about one.
#[derive(Clone, Copy, Default)]
struct Mb {
    skipped: bool,
    /// Without vectors of its own.
    direct: bool,
    intra: bool,
    /// Intra with a mode for each block.
    blocks: bool,
    large: bool,
    chroma_mode: bool,
    /// The coded 8x8 luma blocks; 16 for chroma DC only, 32 for all chroma.
    pattern: u8,
    /// One bit for each block with coefficients: 16 luma, 4 Cb, 4 Cr, Cb DC, Cr DC, luma DC.
    coded: u32,
    /// One bit for each 8x8 block with a reference other than the first, for each list.
    later_ref: [u8; 2],
    /// Sizes of the vector differences for each list and 4x4 block, at most 64.
    diff: [[[u8; 2]; 16]; 2],
    /// Intra mode of each 4x4 block; 2 where there is none.
    mode: [u8; 16],
}

const CB: u32 = 16;
const CHROMA_DC_BIT: u32 = 24;
const LUMA_DC_BIT: u32 = 26;

enum Intra {
    Blocks,
    Raw,
    Whole { mode: u8, pattern: u8 },
}

/// A part of an inter macroblock: place and size in 4x4 blocks, and its lists (1, 2 or both).
#[derive(Clone, Copy)]
struct Part {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    lists: u8,
}

/// Lists of the two halves of a B macroblock, for types 4 to 21 in pairs (table 7-14).
const HALVES: [[u8; 2]; 9] = [[1, 1], [2, 2], [1, 2], [2, 1], [1, 3], [2, 3], [3, 1], [3, 2], [3, 3]];
/// Lists and block size (width, height) of the parts of an 8x8 block in B, for types 1 to 12
/// (table 7-18).
const B_QUARTERS: [(u8, usize, usize); 12] = [
    (1, 2, 2), (2, 2, 2), (3, 2, 2), (1, 2, 1), (1, 1, 2), (2, 2, 1),
    (2, 1, 2), (3, 2, 1), (3, 1, 2), (1, 1, 1), (2, 1, 1), (3, 1, 1),
];

struct Reader<'a> {
    c: Coder<'a>,
    r: &'a Rules,
    s: &'a Start,
    /// The last `width_mbs` macroblocks, by column.
    row: Vec<Mb>,
    left: Option<Mb>,
    above: Option<Mb>,
    corner: Option<Mb>,
    qp_changed: bool,
}

/// Reads one slice. `data` starts after the header's alignment bits and has no emulation prevention
/// bytes. Returns the macroblock after the last one.
///
/// The work is bounded by the time limit, by the size of the picture, and by the data: a macroblock that ends past the
/// end of the data is the last one that is looked at.
// TODO(rusty-bends-overhaul): a slice that passes uses only contexts 0 to 459, ends where its data
// ends, and holds only macroblocks of the picture.
pub(super) fn slice(data: &[u8], r: &Rules, s: &Start) -> Result<usize, String> {
    let all = r.width_mbs * r.height_mbs;
    let mut p = Reader {
        c: Coder::new(data, s.init, s.qp),
        r,
        s,
        row: vec![Mb::default(); r.width_mbs],
        left: None,
        above: None,
        corner: None,
        qp_changed: false,
    };
    for at in s.first_mb..all {
        if at % 64 == 0 && Instant::now() >= r.until {
            return Err("the H.264 picture takes too long to check".into());
        }
        if p.macroblock(at).map_err(|e| format!("damaged H.264: {e} (macroblock {at})"))? {
            return Ok(at + 1);
        }
    }
    Err("damaged H.264: a slice goes on after the last macroblock".into())
}

impl Reader<'_> {
    /// Returns whether the slice ends here.
    fn macroblock(&mut self, at: usize) -> Check<bool> {
        let w = self.r.width_mbs;
        let (x, before) = (at % w, at - self.s.first_mb);
        // The macroblock above the last one: its place in the row was taken by the last one.
        self.corner = if x > 0 { self.above } else { None };
        self.left = (x > 0 && before >= 1).then(|| self.row[x - 1]);
        self.above = (before >= w).then(|| self.row[x]);
        self.row[x] = self.read()?;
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

    /// How many of the macroblocks to the left and above fit `f`.
    fn near(&self, f: impl Fn(&Mb) -> bool) -> usize {
        usize::from(self.left.as_ref().is_some_and(&f)) + usize::from(self.above.as_ref().is_some_and(&f))
    }

    fn read(&mut self) -> Check<Mb> {
        let mut m = Mb { mode: [2; 16], ..Mb::default() };
        let kind = self.s.kind;
        if kind != 2 {
            let context = if kind == 0 { 11 } else { 24 } + self.near(|m| !m.skipped);
            if self.c.bit(context) {
                (m.skipped, m.direct, self.qp_changed) = (true, true, false);
                return Ok(m);
            }
        }
        let mut parts = [Part { x: 0, y: 0, w: 4, h: 4, lists: 0 }; 16];
        let mut n = 0;
        // Whether the parts allow the large transform.
        let mut large_fits = true;
        let intra = match kind {
            0 => self.p_type(&mut parts, &mut n, &mut large_fits)?,
            1 => self.b_type(&mut parts, &mut n, &mut large_fits, &mut m)?,
            _ => {
                let first = 3 + self.near(|m| !m.blocks);
                Some(self.intra_type([first, 6, 7, 8, 9, 10])?)
            }
        };
        let mut whole = false;
        match intra {
            Some(Intra::Raw) => return self.raw(m),
            Some(Intra::Blocks) => {
                (m.intra, m.blocks) = (true, true);
                self.block_modes(&mut m)?;
                self.chroma_mode(&mut m)?;
            }
            Some(Intra::Whole { mode, pattern }) => {
                (m.intra, m.pattern, whole) = (true, pattern, true);
                let ok = match mode {
                    0 => self.usable(&self.above),
                    1 => self.usable(&self.left),
                    2 => true,
                    _ => [&self.above, &self.left, &self.corner].iter().all(|m| self.usable(m)),
                };
                if !ok {
                    return Err("prediction from a missing neighbour");
                }
                self.chroma_mode(&mut m)?;
            }
            None => self.vectors(&mut m, &parts[..n])?,
        }
        if !whole {
            self.pattern(&mut m);
            if m.pattern & 15 != 0 && self.r.transform_8x8 && !m.intra && large_fits {
                m.large = self.large_transform();
            }
        }
        if m.pattern == 0 && !whole {
            self.qp_changed = false;
            return Ok(m);
        }
        self.qp_delta()?;
        self.residual(&mut m, whole)?;
        Ok(m)
    }

    fn large_transform(&mut self) -> bool {
        let context = 399 + self.near(|m| m.large);
        self.c.bit(context)
    }

    /// Type of an intra macroblock (table 7-11). `at` are the contexts of the symbols: not a block
    /// type, all luma, chroma, all chroma, and the two of the mode.
    fn intra_type(&mut self, at: [usize; 6]) -> Check<Intra> {
        if !self.c.bit(at[0]) {
            return Ok(Intra::Blocks);
        }
        if self.c.end() {
            return Ok(Intra::Raw);
        }
        let mut pattern = if self.c.bit(at[1]) { 15 } else { 0 };
        if self.c.bit(at[2]) {
            pattern |= if self.c.bit(at[3]) { 32 } else { 16 };
        }
        if self.r.grey && pattern > 15 {
            return Err("chroma in a grey picture");
        }
        let mode = u8::from(self.c.bit(at[4])) << 1 | u8::from(self.c.bit(at[5]));
        Ok(Intra::Whole { mode, pattern })
    }

    fn p_type(&mut self, parts: &mut [Part; 16], n: &mut usize, large_fits: &mut bool) -> Check<Option<Intra>> {
        if self.c.bit(14) {
            return self.intra_type([17, 18, 19, 19, 20, 20]).map(Some);
        }
        if self.c.bit(15) {
            let rows = self.c.bit(17);
            halves(parts, n, rows, [1, 1]);
        } else if !self.c.bit(16) {
            (parts[0].lists, *n) = (1, 1);
        } else {
            let mut kinds = [(1, 2, 2); 4];
            for k in &mut kinds {
                if !self.c.bit(21) {
                    *k = if !self.c.bit(22) {
                        (1, 2, 1)
                    } else if self.c.bit(23) {
                        (1, 1, 2)
                    } else {
                        (1, 1, 1)
                    };
                }
            }
            quarters(parts, n, &kinds);
            *large_fits = kinds.iter().all(|k| k.1 * k.2 == 4);
        }
        Ok(None)
    }

    fn b_type(&mut self, parts: &mut [Part; 16], n: &mut usize, large_fits: &mut bool, m: &mut Mb) -> Check<Option<Intra>> {
        let first = 27 + self.near(|m| !m.direct);
        if !self.c.bit(first) {
            m.direct = true;
            *large_fits = self.r.direct_8x8;
            return Ok(None);
        }
        if !self.c.bit(30) {
            (parts[0].lists, *n) = (if self.c.bit(32) { 2 } else { 1 }, 1);
            return Ok(None);
        }
        let mut v = usize::from(self.c.bit(31));
        for _ in 0..3 {
            v = v << 1 | usize::from(self.c.bit(32));
        }
        let kind = match v {
            0..=7 => v + 3,
            13 => return self.intra_type([32, 33, 34, 34, 35, 35]).map(Some),
            14 => 11,
            15 => 22,
            _ => (v << 1 | usize::from(self.c.bit(32))) - 4,
        };
        match kind {
            3 => (parts[0].lists, *n) = (3, 1),
            22 => {
                let mut kinds = [(0, 2, 2); 4];
                for k in &mut kinds {
                    if let Some(v) = self.b_quarter() {
                        *k = B_QUARTERS[v];
                    }
                }
                quarters(parts, n, &kinds);
                *large_fits = kinds.iter().all(|k| if k.0 == 0 { self.r.direct_8x8 } else { k.1 * k.2 == 4 });
            }
            _ => halves(parts, n, kind % 2 == 0, HALVES[(kind - 4) / 2]),
        }
        Ok(None)
    }

    /// Type of an 8x8 block of a B macroblock, less one; none for a direct one.
    fn b_quarter(&mut self) -> Option<usize> {
        if !self.c.bit(36) {
            return None;
        }
        if !self.c.bit(37) {
            return Some(usize::from(self.c.bit(39)));
        }
        let mut v = 2;
        if self.c.bit(38) {
            if self.c.bit(39) {
                return Some(10 + usize::from(self.c.bit(39)));
            }
            v = 6;
        }
        v += usize::from(self.c.bit(39)) << 1;
        Some(v + usize::from(self.c.bit(39)))
    }

    /// Raw samples (clause 7.3.5): they start at the next whole byte, and the coder starts again
    /// after them.
    fn raw(&mut self, mut m: Mb) -> Check<Mb> {
        let samples = if self.r.grey { 256 } else { 384 };
        let to = self.c.position().div_ceil(8) + samples * self.r.depth as usize / 8;
        if to >= self.c.data.len() {
            return Err("a slice ends early");
        }
        self.c.start(to);
        self.qp_changed = false;
        (m.intra, m.pattern, m.coded) = (true, 0x2f, u32::MAX);
        Ok(m)
    }

    /// Whether an intra block may be predicted from `m`.
    fn usable(&self, m: &Option<Mb>) -> bool {
        m.as_ref().is_some_and(|m| m.intra || !self.r.const_intra)
    }

    fn block_modes(&mut self, m: &mut Mb) -> Check<()> {
        if self.r.transform_8x8 {
            m.large = self.large_transform();
        }
        let (left, above, corner) = (self.usable(&self.left), self.usable(&self.above), self.usable(&self.corner));
        let size = if m.large { 2 } else { 1 };
        for (x, y) in BLOCK.into_iter().step_by(size * size) {
            // With `const_intra`, an inter neighbour counts as a missing one here too.
            let beside = if x > 0 { Some(m.mode[4 * y + x - 1]) } else { self.left.filter(|_| left).map(|m| m.mode[4 * y + 3]) };
            let over = if y > 0 { Some(m.mode[4 * y + x - 4]) } else { self.above.filter(|_| above).map(|m| m.mode[12 + x]) };
            let likely = beside.zip(over).map_or(2, |(a, b)| a.min(b));
            let mode = if self.c.bit(68) {
                likely
            } else {
                let v = (0..3).fold(0, |v, i| v | u8::from(self.c.bit(69)) << i);
                v + u8::from(v >= likely)
            };
            let (left, above) = (x > 0 || left, y > 0 || above);
            let ok = match mode {
                0 | 3 | 7 => above,
                1 | 8 => left,
                2 => true,
                _ => left && above && if x > 0 || y > 0 { true } else { corner },
            };
            if !ok {
                return Err("prediction from a missing neighbour");
            }
            for i in 0..size * size {
                m.mode[4 * (y + i / size) + x + i % size] = mode;
            }
        }
        Ok(())
    }

    fn chroma_mode(&mut self, m: &mut Mb) -> Check<()> {
        if self.r.grey {
            return Ok(());
        }
        let first = 64 + self.near(|m| m.chroma_mode);
        m.chroma_mode = self.c.bit(first);
        let ok = if !m.chroma_mode {
            true
        } else if !self.c.bit(67) {
            self.usable(&self.left)
        } else if !self.c.bit(67) {
            self.usable(&self.above)
        } else {
            [&self.above, &self.left, &self.corner].iter().all(|m| self.usable(m))
        };
        if ok { Ok(()) } else { Err("prediction from a missing neighbour") }
    }

    /// Reference numbers, then vector differences, of all parts.
    fn vectors(&mut self, m: &mut Mb, parts: &[Part]) -> Check<()> {
        for l in 0..2 {
            // One number for each 8x8 block or larger part.
            for p in parts.iter().filter(|p| p.lists >> l & 1 == 1 && p.x % 2 == 0 && p.y % 2 == 0) {
                if self.s.refs[l] < 2 {
                    continue;
                }
                let (x, y) = (p.x / 2, p.y / 2);
                let beside = if x > 0 { m.later_ref[l] >> (2 * y) & 1 } else { self.left.map_or(0, |m| m.later_ref[l] >> (2 * y + 1) & 1) };
                let over = if y > 0 { m.later_ref[l] >> x & 1 } else { self.above.map_or(0, |m| m.later_ref[l] >> (2 + x) & 1) };
                let mut context = 54 + usize::from(beside + 2 * over);
                let mut v = 0;
                while self.c.bit(context) {
                    v += 1;
                    if v >= self.s.refs[l] {
                        return Err("a reference that the slice does not have");
                    }
                    context = if v == 1 { 58 } else { 59 };
                }
                if v > 0 {
                    for (i, j) in (0..p.h.div_ceil(2)).flat_map(|j| (0..p.w.div_ceil(2)).map(move |i| (i, j))) {
                        m.later_ref[l] |= 1 << (2 * (y + j) + x + i);
                    }
                }
            }
        }
        for l in 0..2 {
            for p in parts.iter().filter(|p| p.lists >> l & 1 == 1) {
                let at = 4 * p.y + p.x;
                let beside = if p.x > 0 { m.diff[l][at - 1] } else { self.left.map_or([0; 2], |m| m.diff[l][at + 3]) };
                let over = if p.y > 0 { m.diff[l][at - 4] } else { self.above.map_or([0; 2], |m| m.diff[l][at + 12]) };
                let d = [self.difference(40, beside[0] + over[0])?, self.difference(47, beside[1] + over[1])?];
                for j in 0..p.h {
                    m.diff[l][at + 4 * j..][..p.w].fill(d);
                }
            }
        }
        Ok(())
    }

    /// One component of a vector difference. Returns its size, at most 64.
    fn difference(&mut self, base: usize, near: u8) -> Check<u8> {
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
        self.c.bypass();
        if v > 1 << 15 {
            return Err("a vector is out of range");
        }
        Ok(v.min(64) as u8)
    }

    fn pattern(&mut self, m: &mut Mb) {
        for b in 0..4 {
            let (x, y) = (b % 2, b / 2);
            let beside = if x > 0 { m.pattern >> (b - 1) & 1 == 0 } else { self.left.is_some_and(|m| m.pattern >> (2 * y + 1) & 1 == 0) };
            let over = if y > 0 { m.pattern >> (b - 2) & 1 == 0 } else { self.above.is_some_and(|m| m.pattern >> (2 + x) & 1 == 0) };
            m.pattern |= u8::from(self.c.bit(73 + usize::from(beside) + 2 * usize::from(over))) << b;
        }
        if self.r.grey {
            return;
        }
        let context = |least: u8| {
            let f = |m: &Option<Mb>| usize::from(m.is_some_and(|m| m.pattern >> 4 >= least));
            f(&self.left) + 2 * f(&self.above)
        };
        let (any, all) = (77 + context(1), 81 + context(2));
        if self.c.bit(any) {
            m.pattern |= if self.c.bit(all) { 32 } else { 16 };
        }
    }

    fn qp_delta(&mut self) -> Check<()> {
        let mut context = 60 + usize::from(self.qp_changed);
        let most = 52 + 6 * (self.r.depth - 8);
        let mut v = 0;
        while self.c.bit(context) {
            context = if v == 0 { 62 } else { 63 };
            v += 1;
            if v > most {
                return Err("a QP step is out of range");
            }
        }
        // Odd numbers are the positive steps, which end one earlier.
        if v == most - 1 {
            return Err("a QP step is out of range");
        }
        self.qp_changed = v != 0;
        Ok(())
    }

    fn residual(&mut self, m: &mut Mb, whole: bool) -> Check<()> {
        if whole {
            self.block(m, LUMA_DC, LUMA_DC_BIT, None, None)?;
        }
        for (i, (x, y)) in BLOCK.into_iter().enumerate() {
            if m.pattern >> (i / 4) & 1 == 0 {
                continue;
            }
            let bit = (4 * y + x) as u32;
            if !m.large {
                let kind = if whole { LUMA_AC } else { LUMA_4X4 };
                self.block(m, kind, bit, (x > 0).then(|| bit - 1), (y > 0).then(|| bit - 4))?;
            } else if i % 4 == 0 {
                self.coefficients(LUMA_8X8)?;
                m.coded |= 0x33 << bit;
            }
        }
        if m.pattern > 15 {
            for c in 0..2 {
                self.block(m, CHROMA_DC, CHROMA_DC_BIT + c, None, None)?;
            }
        }
        if m.pattern > 31 {
            for b in 0..8 {
                let bit = CB + b;
                self.block(m, CHROMA_AC, bit, (b & 1 > 0).then(|| bit - 1), (b & 2 > 0).then(|| bit - 2))?;
            }
        }
        Ok(())
    }

    /// One block, whose place in `Mb::coded` is `bit`. `beside` and `over` are its neighbours
    /// inside the macroblock.
    fn block(&mut self, m: &mut Mb, kind: usize, bit: u32, beside: Option<u32>, over: Option<u32>) -> Check<()> {
        // The matching places at the other edge of a neighbouring macroblock.
        let (right, below) = match bit {
            0..CB => (3, 12),
            CB..CHROMA_DC_BIT => (1, 2),
            _ => (0, 0),
        };
        let coded = |inside: Option<u32>, near: &Option<Mb>, step: u32| match (inside, near) {
            (Some(b), _) => m.coded >> b & 1,
            (None, Some(n)) => n.coded >> (bit + step) & 1,
            (None, None) => u32::from(m.intra),
        };
        let context = coded(beside, &self.left, right) + 2 * coded(over, &self.above, below);
        if self.c.bit(KINDS[kind].coded + context as usize) {
            self.coefficients(kind)?;
            m.coded |= 1 << bit;
        }
        Ok(())
    }

    /// Places and sizes of the coefficients of a coded block (clause 7.3.5.3.3).
    fn coefficients(&mut self, kind: usize) -> Check<()> {
        let k = &KINDS[kind];
        let mut n = 0;
        let mut open = true;
        for i in 0..k.coefficients - 1 {
            let (place, last) = match kind {
                LUMA_8X8 => (usize::from(SIGNIFICANT_8X8[i]), usize::from(LAST_8X8[i])),
                _ => (i, i),
            };
            if self.c.bit(k.significant + place) {
                n += 1;
                if self.c.bit(k.last + last) {
                    open = false;
                    break;
                }
            }
        }
        // Without a last one, the one at the end is there.
        n += u32::from(open);
        let (mut ones, mut larger) = (0, 0);
        for _ in 0..n {
            let first = if larger > 0 { 0 } else { (1 + ones).min(4) };
            if !self.c.bit(k.size + first) {
                ones += 1;
            } else {
                let next = k.size + 5 + larger.min(4 - usize::from(kind == CHROMA_DC));
                larger += 1;
                let mut v = 2;
                while v < 15 && self.c.bit(next) {
                    v += 1;
                }
                if v == 15 {
                    v += self.c.golomb(0)?;
                }
                if v > 1 << (7 + self.r.depth) {
                    return Err("a coefficient is out of range");
                }
            }
            self.c.bypass();
        }
        Ok(())
    }
}

/// Two parts, one above the other (`rows`) or side by side.
fn halves(parts: &mut [Part; 16], n: &mut usize, rows: bool, lists: [u8; 2]) {
    for (i, lists) in lists.into_iter().enumerate() {
        parts[i] = if rows { Part { x: 0, y: 2 * i, w: 4, h: 2, lists } } else { Part { x: 2 * i, y: 0, w: 2, h: 4, lists } };
    }
    *n = 2;
}

/// The parts of four 8x8 blocks, each given by its lists and the size of its parts.
fn quarters(parts: &mut [Part; 16], n: &mut usize, kinds: &[(u8, usize, usize); 4]) {
    for (b, &(lists, w, h)) in kinds.iter().enumerate() {
        for (y, x) in (0..2).step_by(h).flat_map(|y| (0..2).step_by(w).map(move |x| (y, x))) {
            parts[*n] = Part { x: 2 * (b % 2) + x, y: 2 * (b / 2) + y, w, h, lists };
            *n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bits::units;
    use super::super::h264::{check_h264, check_within};
    use std::time::Duration;

    /// 64x48, 8 pictures: P and B with 4 references, two slices each, large transform.
    const INTER: &str = "\
        000000016764000aacd9447b011000000300100000030320f12259600000000168e93874b22c0000016588840067db3f67bf3a12a488\
        35e645c89d52f90147f8ef7447d35d31844ab5218a3e9732a2eea7227ac6cac5d3d7e2e95160077e16db7e479d6c63a852473b82adfd\
        0e586df93a317993a92aa0e85b8ee56661fffffe55d6e256b8389ea82e690dbec7cf07810f5ad4a490b203252d7e327d053c616d0774\
        c1d128483d2f18384a31d0d7c7155a36e8ac66493235a737c723fe3c4d3c07108c156ed56a5bf3666381c39ca871bbd5456f4e56a35f\
        91f7fe6460fdd30789230c907254c60aa548ed585ec8bce763be056e04641fe1490e62dd619570ede5fd4915d8a5283441081969ff22\
        040b36a8d278b7d757adf5c1475d9dae8c53ffbfdb8fae009696c105e423a67eccc4c75440f04a999df3100b053180eb42e40928b0f9\
        a7e6836240d59d17ec235a1e7f2a397823b2ffcb74502ffa157b73244fe02278784b10565a32d0427b0330f7260e4a65fe67ec33b467\
        dd0585fbd914be84ebf6c4211499e78b2ead130c6f9adceab54372ddba184882f6404f6a4d3e436f4d7ffa549c70c49db8330275f6ba\
        d477bfd6de7e53bba55ad6a0d43c53a2276100000165122210015fd71d42394a5043d16d7555124e9c19ba15cada817d77d0bc1c536a\
        f39f7ac2bab927a8ffe196b4ddb7fb446189b8c2b54f12895f4315d61327d143fdc2c639da2d7bf77df8ba362f717fc494bf302607bb\
        21c690ddff6ca5769ed5c7507c61f80601f0ca7e0ef2ccd17da14cf48853d59fed2a632316b2ef097901d20bc49ca85cf32c314b3177\
        d034cc8147230d6a9b97ef8a97a1905c2621cb57a520e7c100000001419a246c477fe34b28fae9fb97d4c17de3ff96dd4a41f5114baa\
        0b5c051499cf7000000141126891b11dff978000000001419e4238853ffb472100000141127908e212ffd58100000001019e613442df\
        bc8000000101127984d10b7fd88000000001019e636a42dff5c4c10000010112798da90b7fd88100000001419a6735082d1329810b7f\
        9d1029610000014112699cd420b44ca6042dffaf8100000001419e852e5112c29fb98100000141127a14b9444b0a7fd7810000000101\
        9ea66a42dfbc8100000101127a99a90b7fd881";
    /// The same in 10 bit, with intra prediction from intra blocks only.
    const DEEP: &str = "\
        00000001676e000aa6cd9447b011000003000100000300320f1225960000000168eae0c4ba2c000001658884006789d2663f178c6f73\
        44bd0386049aee21288b52866952c19d6ed8e28f9b45ad2796ff2543c7a38b7545a86fffedc77d3b785fde0ea999a99bf4107200d3e7\
        06774a4e6adff406540e490c1de48523a7e5e15d1b325b0268c23007fff6c4f4729ece16deaa511d4a0fa226fad25be4baebf6b1a1e2\
        36fd9218f51ff4be44818d3e7abd49a32bad784bbc87fed544a0e3a407c80470f9f2d08043314e7f441f3d63a6e9e23bdc00187ebb75\
        92ddec6ed11c1cd40d502ffdb2e7f9422cac3d30557c4fe037fbe1c768a7466afb9b497b1ca5418fd38a4ba6ce9e5e0ab6cda929cba7\
        dba382960e13f60f86664eb1f83b0a59ae6113c489582479fea9071b90037d4139ed2b358fc0ca24bbf0da1ed4ee11905ed57c870e95\
        9916f50d02121ffb79aae3fc97aa407b9ffdc9dabee03941d9cb47f5701496f562c5ef2ea95b34f666770e7dee9894ec4078dafb2581\
        350bf67e047e6a5eb9c1e3c100000001419a236c477fec8edfb6888de590eef8bcb2841faf7b85e4522355ae77ac00000001419e4178\
        853ffc7c2100000001019e62442dfffc793000000001419a6634a4c1097f734100000001419e8445112c29ffb58100000001019ea544\
        2dffb78100000001419aa734a4c10b7f8181";
    /// 32x32, one picture of noise with raw macroblocks.
    const RAW: &str = "\
        000000016764000aacd9496c0440000003004000000c83c48965800000000168ebe0672c8b00000165888401afec27332139662aa551\
        b02a3c3cea76b6a91ff21d1e8a5d24a5cc1baf7de10f38355d64f75649cca63626ebc2a53cb28bec2ec2e090948db0df847d67edd1cd\
        9a52cc785ac3b9314bb9978455591e2a455b3d0158365b3803b64baf0431cf469bc6d6dc75e9c2a443ccc1808021dfd7df5d80827a48\
        7caed7e7df31c1dd1162fe3a528208be04d53b2a4a7c686a603c1e180cb5542c39fcf351f14566d7b1815e39b9e16514a7a1594aaa5d\
        4c67e4debe1c091e9cc00196db59eee27298d0552a510fba0b031cfcb9c95320286f12592a48973f04f92e36f87ab2c36214ac6b1074\
        c648238789619e8b5551a9bd64b1943f26fb28fc6d2696484c507300b767645b5bfb442677968bf104a781712b363c04cf7a4e5f4641\
        6668108b1c6f7aa8659e769eedd0e1020f52d9611bd2428f51b66329c05d1f4e4930186e40377c51b2d598934b602302831e3066b447\
        525773593fcfe7909f1817a0b461a56a4a0a5d3dd93388c0e932171f3d023a46a6398e24321b772db7d902a88c3d5464c4bfb60f98bc\
        fdea660145190f1be836da5897de0cdd8cef77e576f7af3cd0044e6bbf8f7e4f679b676afe63bd5cd4e5d526c6ffbc13f545b160086c\
        268e96be793551b650105664481077e0ac2519f0071564026d2bd2cebe380dd1e0b6f650007ef80c60132beaf0cd4a05e08de0c8fc66\
        21c38cb90a3ac7f9e8d33307e44601a4bb0e29d264ef3f1f54b6e5053c47cb37227e74c544e6f078624b9d3b25df0c04dca80a1fdf14\
        d38ab61331b09d16cc2dbb92fea41e1677bd05d43a5c3bf32d71ef6b0ce4808d7ff208c2c783d0cc2f74a2f15c6cc6fd86d0d6d96429\
        f366652b0b18a1328afc76a1742bc9854fea84f24fec043a7065416853e24ac408c3b9ef2d4902852785fc2bdaac20c4784c02510370\
        497f46bdedd2bb8346c625b848d1dc26d226753d0d89d7c475a859866dce86140bdee5a4772937804b9c8bbfaea6962c931e577e7994\
        17eef420a6635023b8f62242f0b8d5aad2d1c0502b1d499c5cfdec903c6ab7a6cc01969bf7e7323b7164955848f26e6b79dd0a9219e3\
        0aff903dd8321e041b49017f09ee2ea82b6bcda40923df402ac2791f0a72b6a00a4dc49679f940ac717166be1c0f233a02fb395c0509\
        4a90558fc05b4e3309b823183c1d1283d5065f18f2429da91823a847b35a71dddbc750a6edf278ffb8716645aadbcb316a7bec8aed42\
        7a1d7f0a4787eaa0208c3bd0cc4f3368c54aef231d1fa67dad15e6f83b9071fc6648eb48f0180cefc000f89dec0701e006447c786fe4\
        dd5096385eef12611b59e396cf95f2a1467dfc2e9a72b9c790c9ff0f6bbc74b72d23b79a92d8f1e66d17eb70e9424bb660d31d387c44\
        88acadb5fd20987f58e6b7beecde6c825ea5631726432a4ccc4d821fd705df13209f81169faa0da7907903763e9124d2be4510b47caa\
        1c8b044070654672bf2c61d46f1fd7d6f013d53cc67bc51d4569dbc93e677016020fa4b667830e5245d871b450f8bf59afabde41af29\
        37e66188a0a597abd842914355e15ac3bc1a402b01c360759ac7a9badf67a4fc27ac65b95d80145e5535002d2b8cd00bf1a5f608badd\
        6d3d9b9102b7c068243c0d3c2332fd723f7b965b1f79d5ea822e432d6b11f8327b235e17eecede0937d85c5fb99e8c5a1bc5d3ce1cf1\
        e2f5e60c990cd0dccbf63b18e8dbe28dd26fd1a7f8261958023f31266cb6f365b307a917404144b14a7e54a343e9be8f0a1343ff2cb4\
        2f72af5cb4dfa28c566d4c166b477064d67aac9c38affbca6dc88d9aa53a7f0f6208566581fa316381679ca15b5e17fe32f3b7e62e9c\
        d678b982ee76047aac70f042d5cfd1040cdee0a7bf43c903426208bb2e49efecadcbec918af5cb241c370ea4975a76f3a98959759701\
        3e4935880a0dae2e9b6d880972e705af0718c7871d42f60800acc69b59ec174b7a18edd21ef40b84299e9477860222aece7a72ad461d\
        17af60324ed8e660fca072d656df2683f4b8cc54618764d2d05465ce4cae2192d775a6e153b5fa938714e566002a8ff214ee0ae7e61b\
        5a8c9d5a546c500f43b0d660abc651335324087c66f9c0a52d3e794285b6c0ee3590d06146deb317d46c5fa4a16605b98f655b6cec9a\
        5e72e695d63bb669f9d8713d49dd320440125333802ea36a15dd0bf853efc7c4af970168f2e085c332bb928912acebe6633741cb8ea2\
        10fcb292341f0a67c9e8ded38e87ea60d82f2748d56ee38b3c0db855dc7a96025caf31ed69b4e8b0f320c6f7a6b9618954bee8e0e51a\
        b9138b9c74bac443c3e271fca3c169034511e164d58d48aa340bd260c0057bfc55a428b38ffb7f5d2d024e195b2401d661f053719a9c\
        f17e5f5906e71278ed181b58c6a1cf48453b8a22461ab810a1083725b7d3368bdf0484013b6fc61e625933832dd14ee3e57cef80a0e3\
        241ed33089ab7f1aeb7c1dbdec4438fad2873556823192a81368d9de0823820a8ec69d7aa8720b6eba07df4bb5844ca3b19630907d25\
        d47921981df7188b0a3ad3681eeedd4e54c93bbf4286d79ab12df806aaf2cc8a7fc36c7cb149bab334f554eaf17e909b8c28e2685f47\
        69dc1f2e9d9d3ac11de52fddccd7aad0719769cf92c44ce2a311b951f0d4410c3b50491548e9f98a99e1832f416b090fc855e9a3b31c\
        03e5c9a17bbe8f9f94be4eaa7864005ec49c69f82b670bbbed280c27c0189cebbfdac5636f6fe933711c136dd8d5c5d99b83433a3a48\
        cd549a94847ebe297f108c38a3278339fb1582982bed5af0a76173dde0a867cc93776b0683aba6ae68e93802da96247c85e2f7db20fe\
        66e10c79de0d967797c555ad1128b104151a0d246002e3136f8838712e22fbd740de76b0f56fdc3f9e59a346fb1bfe8fed201d6991d5\
        4cb2c39384a92797f82624b18f03ef35180a7335e58ce616b408e3147b3fc80f27f91b0b538b4bf8195d6d81239dab4b61b13dae3a38\
        c7bf7151b0202afd26076c39d0205eb6b6812d2e1308427467c539540dfc8e146ca2bcf0d29053ccac027785ae32a525c2e5cb10686f\
        dab6d5b5c00d2980462df175b71534cc6f588ea1dd22c674b770c5aa5a80ce61d492731f7e56bde8ad119b0c23acb03c4daeebf195df\
        f68d18f9dd1c53f8eeec9472c795edebe20befce01318edbc835503130fd7cea86df42e1c5dcdab230bcd857709137bd642b66b5dd4a\
        94f0f9dfa17731937978ef7a76793097d94b6d28ffa6391eae89bf7729";

    fn packets(hex: &str) -> Vec<Vec<u8>> {
        let b: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut all: Vec<Vec<u8>> = vec![Vec::new()];
        let mut full = false;
        for u in units(&b) {
            let slice = matches!(u[0] & 31, 1 | 5);
            if full && (!slice || u[1] & 0x80 != 0) {
                all.push(Vec::new());
                full = false;
            }
            full |= slice;
            all.last_mut().unwrap().extend([&[0, 0, 0, 1][..], u].concat());
        }
        all
    }

    #[test]
    fn good_slices_are_read_to_their_last_bit() {
        for (hex, n) in [(INTER, 8), (DEEP, 8), (RAW, 1)] {
            assert_eq!(check_h264(&packets(hex)), Ok(n));
        }
    }

    /// Whatever is changed, the check returns. What it lets through is another legal stream: most of
    /// those bits mean nothing (side data, the free end of a slice's last byte), others are part of
    /// a value that may be anything, like a sign or a raw sample.
    #[test]
    fn damaged_slices_are_refused() {
        for (hex, most) in [(INTER, 15), (DEEP, 20), (RAW, 95)] {
            let good = packets(hex);
            let (mut passed, mut all) = (0, 0);
            for k in 0..good.len() {
                for bit in 0..8 * good[k].len() {
                    let mut p = good.clone();
                    p[k][bit / 8] ^= 0x80 >> (bit % 8);
                    passed += usize::from(check_h264(&p).is_ok());
                    all += 1;
                }
                // A cut always ends a slice before its last macroblock, or takes a slice away.
                let slices = good[k].windows(4).rposition(|w| w[..3] == [0, 0, 1] && matches!(w[3] & 31, 1 | 5)).unwrap();
                for len in slices + 5..good[k].len() {
                    let mut p = good.clone();
                    p[k].truncate(len);
                    assert!(check_h264(&p).is_err(), "packet {k} cut at {len}");
                }
            }
            assert!(passed * 100 < all * most, "{passed} of {all} changed bits were not noticed");
        }
    }

    #[test]
    fn a_missing_or_repeated_slice_is_refused() {
        let good = packets(INTER);
        let u = units(&good[1]);
        assert_eq!(u.len(), 2);
        for order in [vec![0], vec![1], vec![1, 0], vec![0, 1, 1]] {
            let mut p = good.clone();
            p[1] = order.iter().flat_map(|&i| [&[0, 0, 1][..], u[i]].concat()).collect();
            assert!(check_h264(&p).is_err(), "{order:?}");
        }
    }

    #[test]
    fn the_check_gives_up_on_time_and_size() {
        let mut p = packets(INTER);
        assert!(check_within(&p, Duration::ZERO).unwrap_err().contains("too long"));
        // Zero words may follow a slice, but not without end.
        p.last_mut().unwrap().extend([0, 0, 3]);
        assert_eq!(check_h264(&p), Ok(8));
        p.last_mut().unwrap().extend([0, 0, 3].repeat(1 << 20));
        assert!(check_h264(&p).unwrap_err().contains("more data"));
    }
}
