//! Reads the macroblocks of an H.264 slice (ITU-T H.264, clauses 7.3.4 and 7.3.5) and checks every
//! value on the way. [`super::h264_cabac`] and [`super::h264_cavlc`] read the single values.
//!
//! The decoder on the processor draws what comes out of here. A decoder core of the card reads its
//! slices itself, so there a pass over them is only a check: a damaged CABAC slice can send a core to
//! context memory that nothing has written since the card was reset. The core reports an
//! uncorrectable memory error, and the driver answers with a reset of the whole card.
//!
//! Frame pictures in 4:2:0 or grey only, which is all the parameter sets let through.

use std::time::Instant;

use super::h264_cabac::Cabac;
use super::h264_cavlc::Cavlc;
use crate::native::jpeg::ZIGZAG_8X8;

/// What the slice data depends on.
#[derive(Clone, Debug)]
pub(crate) struct Rules {
    pub width_mbs: usize,
    pub height_mbs: usize,
    pub depth: u32,
    pub grey: bool,
    pub direct_8x8: bool,
    pub transform_8x8: bool,
    pub const_intra: bool,
    pub cabac: bool,
    /// When to give up.
    pub until: Instant,
}

/// What a slice header says about the slice data.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Start {
    /// 0 for P, 1 for B, 2 for I.
    pub kind: u32,
    pub refs: [u32; 2],
    /// The table with the context start values; only CABAC has one.
    pub init: usize,
    pub qp: i32,
    pub first_mb: usize,
    /// The first bit of the slice data in the unit's payload; a whole byte for CABAC.
    pub bit: usize,
}

pub(super) type Check<T> = Result<T, &'static str>;

pub(crate) const ZIGZAG_4X4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Kinds of coefficient blocks, in the order of `ctxBlockCat`.
pub(super) const LUMA_DC: usize = 0;
pub(super) const LUMA_AC: usize = 1;
pub(super) const LUMA_4X4: usize = 2;
pub(super) const CHROMA_DC: usize = 3;
pub(super) const CHROMA_AC: usize = 4;
pub(super) const LUMA_8X8: usize = 5;
/// Coefficients of a block of each kind.
pub(super) const LENGTH: [usize; 6] = [16, 15, 16, 4, 15, 64];

/// The places of the coefficients of an 8x8 block that is sent as four blocks (clause 7.3.5.3.2).
const SPLIT_8X8: [[u8; 16]; 4] = {
    let mut t = [[0; 16]; 4];
    let mut i = 0;
    while i < 64 {
        t[i % 4][i / 4] = ZIGZAG_8X8[i];
        i += 1;
    }
    t
};

/// Column and row of the 4x4 luma blocks in coding order.
pub(super) const BLOCK: [(usize, usize); 16] = [
    (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1),
    (0, 2), (1, 2), (0, 3), (1, 3), (2, 2), (3, 2), (2, 3), (3, 3),
];

/// Bits of [`Macroblock::coded`]: 16 luma blocks by row and column, 4 Cb, 4 Cr, then the DC blocks.
pub(super) const CB: u32 = 16;
pub(super) const CHROMA_DC_BIT: u32 = 24;
pub(super) const LUMA_DC_BIT: u32 = 26;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum Kind {
    /// P without anything of its own.
    #[default]
    Skipped,
    /// B whose vectors all come from other macroblocks.
    Direct,
    Parts,
    /// Intra with a mode for each block.
    Blocks,
    /// Intra with one mode: 0 vertical, 1 horizontal, 2 DC, 3 plane.
    Whole(u8),
    /// The samples themselves, in `levels`.
    Raw,
}

/// A part of an inter macroblock: place and size in 4x4 blocks, and its lists (1, 2 or both; none
/// for one that takes its vectors from other macroblocks).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Part {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub lists: u8,
}

/// What a slice says about one macroblock. Values that do not apply to its kind are left over from
/// earlier ones.
pub(crate) struct Macroblock {
    pub(super) kind: Kind,
    pub(super) parts: [Part; 16],
    pub(super) count: usize,
    /// Reference numbers for each list and 8x8 block.
    pub(super) refs: [[u8; 4]; 2],
    /// Vector differences for each list, at the first 4x4 block of the part.
    pub(super) diff: [[[i16; 2]; 16]; 2],
    /// Intra mode of each 4x4 block.
    pub(super) modes: [u8; 16],
    pub(super) chroma_mode: u8,
    pub(super) large: bool,
    /// The luma QP from here on.
    pub(super) qp: i32,
    /// Which blocks have coefficients.
    pub(super) coded: u32,
    pub(super) luma_dc: [i32; 16],
    pub(super) chroma_dc: [[i32; 4]; 2],
    /// Coefficients by row and column of their block: the luma blocks in coding order, then Cb and
    /// Cr. Whoever uses a block has to set it to zero again.
    pub(super) levels: [i32; 384],
}

impl Macroblock {
    pub(super) fn new(qp: i32) -> Self {
        Self {
            kind: Kind::Skipped,
            parts: [Part::default(); 16],
            count: 0,
            refs: [[0; 4]; 2],
            diff: [[[0; 2]; 16]; 2],
            modes: [2; 16],
            chroma_mode: 0,
            large: false,
            qp,
            coded: 0,
            luma_dc: [0; 16],
            chroma_dc: [[0; 4]; 2],
            levels: [0; 384],
        }
    }
}

pub(super) enum Intra {
    Blocks,
    Raw,
    Whole { mode: u8, pattern: u8 },
}

/// The type of a macroblock that is not skipped.
pub(super) enum Type {
    Intra(Intra),
    Direct,
    One { lists: u8 },
    /// Two parts, one above the other (`rows`) or side by side.
    Halves { rows: bool, lists: [u8; 2] },
    /// Four 8x8 blocks; all use the first reference if `first` says so.
    Quarters { first: bool },
}

/// Lists of the two halves of a B macroblock, for types 4 to 21 in pairs (table 7-14).
const HALVES: [[u8; 2]; 9] = [[1, 1], [2, 2], [1, 2], [2, 1], [1, 3], [2, 3], [3, 1], [3, 2], [3, 3]];

/// Lists and part size (width, height) of an 8x8 block.
pub(super) type Quarter = (u8, usize, usize);

/// The 8x8 blocks of P by their number (table 7-17).
pub(super) const P_QUARTERS: [Quarter; 4] = [(1, 2, 2), (1, 2, 1), (1, 1, 2), (1, 1, 1)];
/// The 8x8 blocks of B by their number (table 7-18).
pub(super) const B_QUARTERS: [Quarter; 13] = [
    (0, 2, 2), (1, 2, 2), (2, 2, 2), (3, 2, 2), (1, 2, 1), (1, 1, 2), (2, 2, 1),
    (2, 1, 2), (3, 2, 1), (3, 1, 2), (1, 1, 1), (2, 1, 1), (3, 1, 1),
];

/// The inter type of a B macroblock by its number (table 7-14).
pub(super) fn b_type(n: usize) -> Type {
    match n {
        0 => Type::Direct,
        1..=3 => Type::One { lists: n as u8 },
        22 => Type::Quarters { first: false },
        _ => Type::Halves { rows: n % 2 == 0, lists: HALVES[(n - 4) / 2] },
    }
}

/// How the values of a slice are written. `near` counts the macroblocks to the left and above for
/// which the context asks, or holds what they have.
pub(super) trait Code {
    /// Whether each of the four parts of an 8x8 block is sent, with a count of its coefficients.
    const COUNTS: bool;
    fn skipped(&mut self, b: bool, near: usize) -> Check<bool>;
    fn kind(&mut self, slice: u32, grey: bool, near: usize) -> Check<Type>;
    fn quarter(&mut self, b: bool) -> Check<Quarter>;
    fn large(&mut self, near: usize) -> Check<bool>;
    /// `None` for the likely mode.
    fn mode(&mut self) -> Check<Option<u8>>;
    fn chroma_mode(&mut self, near: usize) -> Check<u8>;
    /// Below `count`, which is at least 2.
    fn reference(&mut self, near: usize, count: u32) -> Check<u32>;
    fn difference(&mut self, axis: usize, near: u8) -> Check<i32>;
    /// The coded 8x8 luma blocks; 16 for chroma DC only, 32 for all chroma.
    fn pattern(&mut self, intra: bool, grey: bool, near: [Option<u8>; 2]) -> Check<u8>;
    /// `again`: the macroblock before had one that was not zero.
    fn qp_step(&mut self, again: bool) -> Check<i32>;
    fn raw(&mut self, depth: u32, samples: &mut [i32]) -> Check<()>;
    /// One block of coefficients. `near`: how many the blocks to the left and above have; `to` gets
    /// each at its place in `scan`. Returns how many there are.
    fn block(&mut self, kind: usize, near: [Option<u8>; 2], intra: bool, scan: &[u8], to: &mut [i32]) -> Check<u8>;
    /// Whether the slice ends after this macroblock.
    fn end(&mut self) -> Check<bool>;
}

/// The first coefficient that is too large for the bit depth.
pub(super) const fn too_large(depth: u32) -> u32 {
    (1 << (7 + depth)) + 1
}

/// Unpacks samples of `depth` bits that start at a whole byte.
pub(super) fn raw_samples(data: &[u8], depth: u32, to: &mut [i32]) {
    let (mut value, mut bits) = (0u32, 0);
    let mut data = data.iter();
    for t in to {
        while bits < depth {
            value = value << 8 | u32::from(*data.next().unwrap_or(&0));
            bits += 8;
        }
        bits -= depth;
        *t = (value >> bits & ((1 << depth) - 1)) as i32;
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
    pattern: u8,
    /// How many coefficients each block has, in the order of [`Macroblock::coded`].
    counts: [u8; 27],
    /// One bit for each 8x8 block with a reference other than the first, for each list.
    later_ref: [u8; 2],
    /// Sizes of the vector differences for each list and 4x4 block, at most 64.
    diff: [[[u8; 2]; 16]; 2],
    /// Intra mode of each 4x4 block; 2 where there is none.
    mode: [u8; 16],
}

struct Reader<'a, C> {
    c: C,
    r: &'a Rules,
    s: &'a Start,
    out: Macroblock,
    /// The last `width_mbs` macroblocks, by column.
    row: Vec<Mb>,
    left: Option<Mb>,
    above: Option<Mb>,
    corner: Option<Mb>,
    qp_changed: bool,
}

/// Reads one slice and gives every macroblock to `each`, with its number. `data` is the unit's
/// payload without emulation prevention bytes. Returns the macroblock after the last one.
///
/// The work is bounded by the time limit, by the size of the picture, and by the data: a macroblock
/// that ends past the end of the data is the last one that is looked at.
// TODO(proof #1217): a slice that passes uses only contexts 0 to 459, ends where its data
// ends, and holds only macroblocks of the picture.
pub(crate) fn slice(
    data: &[u8],
    r: &Rules,
    s: &Start,
    each: impl FnMut(usize, &mut Macroblock) -> Result<(), String>,
) -> Result<usize, String> {
    if r.cabac {
        let data = data.get(s.bit / 8..).unwrap_or(&[]);
        read(Cabac::new(data, s.init, s.qp, r.depth), r, s, each)
    } else {
        read(Cavlc::new(data, s.bit, r.depth), r, s, each)
    }
}

fn read<C: Code>(
    c: C,
    r: &Rules,
    s: &Start,
    mut each: impl FnMut(usize, &mut Macroblock) -> Result<(), String>,
) -> Result<usize, String> {
    let all = r.width_mbs * r.height_mbs;
    let row = vec![Mb::default(); r.width_mbs];
    let mut p = Reader { c, r, s, out: Macroblock::new(s.qp), row, left: None, above: None, corner: None, qp_changed: false };
    for at in s.first_mb..all {
        if at % 64 == 0 && Instant::now() >= r.until {
            return Err("the H.264 picture takes too long to read".into());
        }
        let end = p.macroblock(at).map_err(|e| format!("damaged H.264: {e} (macroblock {at})"))?;
        each(at, &mut p.out)?;
        if end {
            return Ok(at + 1);
        }
    }
    Err("damaged H.264: a slice goes on after the last macroblock".into())
}

impl<C: Code> Reader<'_, C> {
    /// Returns whether the slice ends here.
    fn macroblock(&mut self, at: usize) -> Check<bool> {
        let w = self.r.width_mbs;
        let (x, before) = (at % w, at - self.s.first_mb);
        // The macroblock above the last one: its place in the row was taken by the last one.
        self.corner = if x > 0 { self.above } else { None };
        self.left = (x > 0 && before >= 1).then(|| self.row[x - 1]);
        self.above = (before >= w).then(|| self.row[x]);
        self.row[x] = self.read()?;
        self.c.end()
    }

    /// How many of the macroblocks to the left and above fit `f`.
    fn near(&self, f: impl Fn(&Mb) -> bool) -> usize {
        usize::from(self.left.as_ref().is_some_and(&f)) + usize::from(self.above.as_ref().is_some_and(&f))
    }

    fn read(&mut self) -> Check<Mb> {
        let mut m = Mb { mode: [2; 16], ..Mb::default() };
        let kind = self.s.kind;
        (self.out.coded, self.out.large) = (0, false);
        if kind != 2 {
            let near = self.near(|m| !m.skipped);
            if self.c.skipped(kind == 1, near)? {
                self.out.kind = if kind == 1 { Kind::Direct } else { Kind::Skipped };
                (m.skipped, m.direct, self.qp_changed) = (true, true, false);
                return Ok(m);
            }
        }
        let near = if kind == 1 { self.near(|m| !m.direct) } else { self.near(|m| !m.blocks) };
        // Whether the parts allow the large transform.
        let mut large_fits = true;
        let mut first = false;
        self.out.kind = Kind::Parts;
        match self.c.kind(kind, self.r.grey, near)? {
            Type::Intra(i) => return self.intra(m, i),
            Type::Direct => {
                (self.out.kind, self.out.count, m.direct) = (Kind::Direct, 0, true);
                large_fits = self.r.direct_8x8;
            }
            Type::One { lists } => {
                self.out.parts[0] = Part { x: 0, y: 0, w: 4, h: 4, lists };
                self.out.count = 1;
            }
            Type::Halves { rows, lists } => {
                for (i, lists) in lists.into_iter().enumerate() {
                    self.out.parts[i] =
                        if rows { Part { x: 0, y: 2 * i, w: 4, h: 2, lists } } else { Part { x: 2 * i, y: 0, w: 2, h: 4, lists } };
                }
                self.out.count = 2;
            }
            Type::Quarters { first: f } => {
                first = f;
                self.out.count = 0;
                for b in 0..4 {
                    let (lists, w, h) = self.c.quarter(kind == 1)?;
                    large_fits &= if lists == 0 { self.r.direct_8x8 } else { w * h == 4 };
                    for (y, x) in (0..2).step_by(h).flat_map(|y| (0..2).step_by(w).map(move |x| (y, x))) {
                        self.out.parts[self.out.count] = Part { x: 2 * (b % 2) + x, y: 2 * (b / 2) + y, w, h, lists };
                        self.out.count += 1;
                    }
                }
            }
        }
        self.vectors(&mut m, first)?;
        self.pattern(&mut m)?;
        if m.pattern & 15 != 0 && self.r.transform_8x8 && large_fits {
            self.large(&mut m)?;
        }
        self.residual(&mut m, false)?;
        Ok(m)
    }

    fn intra(&mut self, mut m: Mb, kind: Intra) -> Check<Mb> {
        m.intra = true;
        match kind {
            Intra::Raw => {
                let samples = if self.r.grey { 256 } else { 384 };
                self.c.raw(self.r.depth, &mut self.out.levels[..samples])?;
                (self.out.kind, self.qp_changed) = (Kind::Raw, false);
                (m.pattern, m.counts) = (0x2f, [16; 27]);
                return Ok(m);
            }
            Intra::Blocks => {
                (self.out.kind, m.blocks) = (Kind::Blocks, true);
                self.block_modes(&mut m)?;
                self.chroma_mode(&mut m)?;
                self.pattern(&mut m)?;
                self.residual(&mut m, false)?;
            }
            Intra::Whole { mode, pattern } => {
                (self.out.kind, m.pattern) = (Kind::Whole(mode), pattern);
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
                self.residual(&mut m, true)?;
            }
        }
        Ok(m)
    }

    fn large(&mut self, m: &mut Mb) -> Check<()> {
        let near = self.near(|m| m.large);
        m.large = self.c.large(near)?;
        self.out.large = m.large;
        Ok(())
    }

    /// Whether an intra block may be predicted from `m`.
    fn usable(&self, m: &Option<Mb>) -> bool {
        m.as_ref().is_some_and(|m| m.intra || !self.r.const_intra)
    }

    fn block_modes(&mut self, m: &mut Mb) -> Check<()> {
        if self.r.transform_8x8 {
            self.large(m)?;
        }
        let (left, above, corner) = (self.usable(&self.left), self.usable(&self.above), self.usable(&self.corner));
        let size = if m.large { 2 } else { 1 };
        for (x, y) in BLOCK.into_iter().step_by(size * size) {
            // With `const_intra`, an inter neighbour counts as a missing one here too.
            let beside = if x > 0 { Some(m.mode[4 * y + x - 1]) } else { self.left.filter(|_| left).map(|m| m.mode[4 * y + 3]) };
            let over = if y > 0 { Some(m.mode[4 * y + x - 4]) } else { self.above.filter(|_| above).map(|m| m.mode[12 + x]) };
            let likely = beside.zip(over).map_or(2, |(a, b)| a.min(b));
            let mode = self.c.mode()?.map_or(likely, |v| v + u8::from(v >= likely));
            let (left, above) = (x > 0 || left, y > 0 || above);
            let ok = match mode {
                0 | 3 | 7 => above,
                1 | 8 => left,
                2 => true,
                _ => left && above && (x > 0 && y > 0 || (x > 0 || y > 0) || corner),
            };
            if !ok {
                return Err("prediction from a missing neighbour");
            }
            for i in 0..size * size {
                m.mode[4 * (y + i / size) + x + i % size] = mode;
            }
        }
        self.out.modes = m.mode;
        Ok(())
    }

    fn chroma_mode(&mut self, m: &mut Mb) -> Check<()> {
        if self.r.grey {
            return Ok(());
        }
        let near = self.near(|m| m.chroma_mode);
        let mode = self.c.chroma_mode(near)?;
        (m.chroma_mode, self.out.chroma_mode) = (mode != 0, mode);
        let ok = match mode {
            0 => true,
            1 => self.usable(&self.left),
            2 => self.usable(&self.above),
            _ => [&self.above, &self.left, &self.corner].iter().all(|m| self.usable(m)),
        };
        if ok { Ok(()) } else { Err("prediction from a missing neighbour") }
    }

    /// Reference numbers, then vector differences, of all parts. `first`: no numbers are sent.
    fn vectors(&mut self, m: &mut Mb, first: bool) -> Check<()> {
        for l in 0..2 {
            // One number for each 8x8 block or larger part.
            for p in &self.out.parts[..self.out.count] {
                if p.lists >> l & 1 == 0 || p.x % 2 != 0 || p.y % 2 != 0 {
                    continue;
                }
                let (x, y) = (p.x / 2, p.y / 2);
                let mut v = 0;
                if self.s.refs[l] > 1 && !first {
                    let beside = if x > 0 { m.later_ref[l] >> (2 * y) & 1 } else { self.left.map_or(0, |m| m.later_ref[l] >> (2 * y + 1) & 1) };
                    let over = if y > 0 { m.later_ref[l] >> x & 1 } else { self.above.map_or(0, |m| m.later_ref[l] >> (2 + x) & 1) };
                    v = self.c.reference(usize::from(beside + 2 * over), self.s.refs[l])?;
                    if v >= self.s.refs[l] {
                        return Err("a reference that the slice does not have");
                    }
                }
                for (i, j) in (0..p.h.div_ceil(2)).flat_map(|j| (0..p.w.div_ceil(2)).map(move |i| (i, j))) {
                    let b = 2 * (y + j) + x + i;
                    m.later_ref[l] |= u8::from(v > 0) << b;
                    self.out.refs[l][b] = v as u8;
                }
            }
        }
        for l in 0..2 {
            for p in &self.out.parts[..self.out.count] {
                if p.lists >> l & 1 == 0 {
                    continue;
                }
                let at = 4 * p.y + p.x;
                let beside = if p.x > 0 { m.diff[l][at - 1] } else { self.left.map_or([0; 2], |m| m.diff[l][at + 3]) };
                let over = if p.y > 0 { m.diff[l][at - 4] } else { self.above.map_or([0; 2], |m| m.diff[l][at + 12]) };
                let mut size = [0; 2];
                for (axis, size) in size.iter_mut().enumerate() {
                    let v = self.c.difference(axis, beside[axis] + over[axis])?;
                    let v16 = i16::try_from(v).map_err(|_| "a vector is out of range")?;
                    self.out.diff[l][at][axis] = v16;
                    *size = v.unsigned_abs().min(64) as u8;
                }
                for j in 0..p.h {
                    m.diff[l][at + 4 * j..][..p.w].fill(size);
                }
            }
        }
        Ok(())
    }

    fn pattern(&mut self, m: &mut Mb) -> Check<()> {
        let near = [&self.left, &self.above].map(|m| m.as_ref().map(|m| m.pattern));
        m.pattern = self.c.pattern(m.intra, self.r.grey, near)?;
        Ok(())
    }

    /// The coefficients, after the QP step that comes with them.
    fn residual(&mut self, m: &mut Mb, whole: bool) -> Check<()> {
        if m.pattern == 0 && !whole {
            self.qp_changed = false;
            return Ok(());
        }
        let extra = 6 * (self.r.depth as i32 - 8);
        let step = self.c.qp_step(self.qp_changed)?;
        if step < -(26 + extra / 2) || step > 25 + extra / 2 {
            return Err("a QP step is out of range");
        }
        self.qp_changed = step != 0;
        self.out.qp = (self.out.qp + step + 52 + 2 * extra) % (52 + extra) - extra;
        if whole {
            self.out.luma_dc = [0; 16];
            self.block(m, LUMA_DC, LUMA_DC_BIT, &ZIGZAG_4X4, 0)?;
        }
        for (i, (x, y)) in BLOCK.into_iter().enumerate() {
            if m.pattern >> (i / 4) & 1 == 0 {
                continue;
            }
            let bit = (4 * y + x) as u32;
            if !m.large {
                let (kind, scan) = if whole { (LUMA_AC, &ZIGZAG_4X4[1..]) } else { (LUMA_4X4, &ZIGZAG_4X4[..]) };
                self.block(m, kind, bit, scan, 16 * i)?;
            } else if C::COUNTS {
                self.block(m, LUMA_4X4, bit, &SPLIT_8X8[i % 4], 64 * (i / 4))?;
            } else if i % 4 == 0 {
                let n = self.c.block(LUMA_8X8, [None; 2], m.intra, &ZIGZAG_8X8, &mut self.out.levels[16 * i..][..64])?;
                for b in [bit, bit + 1, bit + 4, bit + 5] {
                    m.counts[b as usize] = n;
                }
                self.out.coded |= 0x33 << bit;
            }
            if m.large && i % 4 == 3 && self.out.coded & 0x33 << (bit - 5) != 0 {
                self.out.coded |= 0x33 << (bit - 5);
            }
        }
        if m.pattern > 15 {
            self.out.chroma_dc = [[0; 4]; 2];
            for c in 0..2 {
                self.block(m, CHROMA_DC, CHROMA_DC_BIT + c, &[0, 1, 2, 3], 0)?;
            }
        }
        if m.pattern > 31 {
            for b in 0..8 {
                self.block(m, CHROMA_AC, CB + b, &ZIGZAG_4X4[1..], 256 + 16 * b as usize)?;
            }
        }
        Ok(())
    }

    /// One block, whose place in `Macroblock::coded` is `bit`; its coefficients go to `levels` from
    /// `to` on, or to the DC values.
    fn block(&mut self, m: &mut Mb, kind: usize, bit: u32, scan: &[u8], to: usize) -> Check<()> {
        // With counts, the luma DC values go by the neighbours of the first block.
        let at = if C::COUNTS && kind == LUMA_DC { 0 } else { bit as usize };
        // The blocks beside and above in here, or else at the other edge of a neighbour.
        let [beside, over] = match at {
            0..16 => [(at % 4 > 0, 1, 3), (at > 3, 4, 12)],
            16..24 => [(at % 2 > 0, 1, 1), (at & 2 > 0, 2, 2)],
            _ => [(false, 0, 0); 2],
        };
        let count = |(inside, back, step): (bool, usize, usize), near: &Option<Mb>| {
            if inside { Some(m.counts[at - back]) } else { near.as_ref().map(|n| n.counts[at + step]) }
        };
        let near = [count(beside, &self.left), count(over, &self.above)];
        let o = &mut self.out;
        let to = match kind {
            LUMA_DC => &mut o.luma_dc[..],
            CHROMA_DC => &mut o.chroma_dc[(bit - CHROMA_DC_BIT) as usize][..],
            _ => &mut o.levels[to..][..if m.large && kind == LUMA_4X4 { 64 } else { 16 }],
        };
        let n = self.c.block(kind, near, m.intra, scan, to)?;
        m.counts[bit as usize] = n;
        o.coded |= u32::from(n > 0) << bit;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::native::bits::units;
    use crate::native::h264::tests::CAVLC_INTER;
    use crate::native::h264::{check_h264, check_within};
    use crate::soft::Decoder;
    use crate::MediaCodec;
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

    /// 64x48, 7 pictures: B whose blocks take their references from another picture, one slice each.
    const TEMPORAL: &str = "\
        000000016764000aacd9447b011000000300100000030100f12259600000000168ebe0c4b22c000001658884017fd427d01d0e4b1f08\
        6ef7299c8e6ba03eabf03d5401953782d933b2633bf07d610d4b0a366b2ec22947a34b7e213fbe9518ea148f538db07c7cb0dbf27462\
        f1d3bb1c37fdea1db3dd6ff97ffd08d51c1f9a720975522f8beeacff01c4d08b802c77d37b5d2e2fc6f988be681a1f010ffd46be7689\
        f6aaf925e0fed475c9dd5eea727393bc9783ffa3aa92fea96c54ee10b6e66bb01e8c6097bc5043296d9fb7fdb4f6410a872d627d800f\
        72c50913749d7bf390e1e3d6cc9f6af429d392c78194242eff206a9bf5aed980d465334e350f8df99382957e7ce7a9da9a27dfe990f2\
        9ad1c00b97c1d4795162e91fcbf49deb1ac06515e4bbd575881f54e212d88791897a887e8eaac6786b78654b9bac957c543a1b965436\
        85869cd25d44fd3496cca988c1b47245d01777a77901dfa8d37f97ae32aeeceb835738ccdf1f48acbee8d96dafdbe2b1fa67a121bc56\
        cea003c648da8584864cb8f3d0b50f8c7d5b9b21695ef882bdca0da726527e853d30daa1f857f70fd55138d087a486cbd3400dbe9604\
        6e38fb48b004a129dbfbafb0d0009abdf15eb6c5ab7f425d987b8a3ef8b63e49a62d07dd90c1c665cc12f28a66124849216a49c7ab85\
        ce3057b660979c99a82bf0e5202d959137ad99c26a4ae9f3fb1d5cc1f7b1a44adfe95653d7fd4fb778ee0b0c6e9d61a45bce7a09eb7b\
        e3571dd1387fe100000001419a246c447fe7bff39c2870c0b024e37d7828a0417067b000000001419e423888fff5926340f83fe2eabb\
        00000001019e6134477ffa2a1c304200000001019e636a477fab8100000001419a6649a84168994c14f1dff7900c2ee100000001019e\
        852a477fab81";

    /// 48x32, 5 pictures: I, P, B, P, B in CAVLC, each B with temporal prediction.
    const ONE_GOP_CAVLC: &str = "\
        000000016764000aacecd6c044000003000400000300403c4894e00000000168caa0c4b22c0000000165888403fa21115706042fc380\
        00f7f8012f49c795f603a4132c6457f11f463acd893dc310c375abf7a65b8b27f3adef3cd479e5965c7a39b1d88df48f3629d1be8101\
        11cb0a06228019cd384c78743d8d7b38fcf03fa42b20f774707b072a641457048accf1a2a845423f1b5383c59c4fdfd2f10000573800\
        e6e49c6cafb3def3a3d27dda39b3e46fa377feea022a4954f4666918afad3b5d34483aa29a2cb75608140ec03602211bcb01d35a0a07\
        92ab7e700be9ef8737ffbf36b367d946771be7062d96dc7bf38c3819822182d4dd7b27d9710dfb04328261a62ae8a354e90bc0a75a3f\
        cbbe1490970ab26c332f31fc385c848941d197812d9d2f5c37bf996530ab15598ab236d3c3a0341868668f61414d23ec942e22868a8c\
        0d14dc7bf182a581a36c393cba22b20cc33f1ddffefc8003e10fc1679fc410288010bcf73d7dcc3c8573c3c85733e780010604002410\
        123118e27c30f681d02f00000001419a299fe7840aba855200200d338c6e00a1c04474886050e68000000001019e44e13e7859403a01\
        4f2a9fff3400000001419a503fe79dd23df5fe6800000001019e6ce139e0";
    /// The pictures behind the first one in CABAC, and before them the set that they name (number 1).
    const ONE_GOP_CABAC: &str = "\
        00000001685aa8312c8b0000000141990a67ffdea50d9c8a03f182f0b71ffaee4c150b792e0000c2eb623f00000001019d113927fee1\
        194757a174bfcfa73381000000014199140fffdd3ab8e83d6000000001019d1b3927c081";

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

    fn decode(p: &[Vec<u8>]) -> Result<(), String> {
        let mut d = Decoder::new(MediaCodec::H264, (4096, 4096)).unwrap();
        p.iter().enumerate().try_for_each(|(n, p)| d.picture(p, true).map(|_| ()).map_err(|e| format!("picture {n}: {e}")))
    }

    #[test]
    fn good_slices_are_read_to_their_last_bit() {
        for (hex, n) in [(INTER, 8), (DEEP, 8), (TEMPORAL, 7), (RAW, 1)] {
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

    /// The first bit of a unit says that it is damaged. The check refuses it in every kind of unit, also
    /// where all the rest is whole: the decoder on the processor still reads such a file.
    #[test]
    fn a_unit_with_its_first_bit_set_is_refused() {
        for hex in [INTER, CAVLC_INTER, DEEP, TEMPORAL] {
            let good = packets(hex);
            assert_eq!((check_h264(&good), decode(&good)), (Ok(good.len()), Ok(())));
            for k in 0..good.len() {
                for n in 0..units(&good[k]).len() {
                    let mut p = good.clone();
                    p[k] = units(&good[k]).iter().enumerate().flat_map(|(i, u)| [&[0, 0, 0, 1, u[0] ^ if i == n { 0x80 } else { 0 }][..], &u[1..]].concat()).collect();
                    let e = format!("picture {k}: damaged video: the first bit of a unit is set");
                    assert_eq!((check_h264(&p), decode(&p)), (Err(e), Ok(())), "picture {k}, unit {n}");
                }
            }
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

    /// Every slice that is left is whole, but the pictures after a lost reference do not fit.
    #[test]
    fn a_lost_reference_picture_is_noticed() {
        for hex in [INTER, DEEP, TEMPORAL] {
            let good = packets(hex);
            for k in 0..good.len() - 1 {
                let mut p = good.clone();
                let lost = p.remove(k);
                let reference = units(&lost).iter().any(|u| matches!(u[0] & 31, 1 | 5) && u[0] & 0x60 != 0);
                // (without one that is no reference, the stream is a legal one)
                assert_eq!(check_h264(&p).is_err(), reference, "picture {k}");
            }
        }
    }

    /// One changed bit in a repeated parameter set says CAVLC: the slices after it are still read.
    #[test]
    fn a_stream_does_not_leave_cabac_unread() {
        // The key frame twice: the headers of its slices can be read in both ways.
        let first = packets(INTER).swap_remove(0);
        let at = first.windows(3).position(|w| w == [1, 0x68, 0xe9]).unwrap() + 2;
        let mut second = first.clone();
        // (the numbers of both sets, then the bit)
        second[at] ^= 0x20;
        assert_eq!(check_h264(&[first.clone(), first.clone()]), Ok(2));
        assert_eq!(check_h264(&[second.clone()]), Ok(1));
        assert!(check_h264(&[first, second]).unwrap_err().starts_with("picture 1"));
    }

    /// One changed bit in a slice header, and every list is still full. Only the blocks show that a
    /// picture is missing, some of them through the references of another picture. The decoder, which
    /// finds the vectors as well, ends at the same picture; whatever passes here it decodes.
    #[test]
    fn a_block_without_its_picture_is_refused_where_the_decoder_ends() {
        let good = packets(TEMPORAL);
        let mut passed = 0;
        for k in 1..good.len() {
            for bit in 0..8 * good[k].len().min(16) {
                let mut p = good.clone();
                p[k][bit / 8] ^= 0x80 >> (bit % 8);
                let checked = check_h264(&p);
                if let Some((_, _, ends)) = [(1, 52, 6), (2, 51, 3), (2, 52, 6), (3, 51, 3), (5, 51, 6)].iter().find(|f| (f.0, f.1) == (k, bit)) {
                    let e = format!("picture {ends}: a picture that is needed for a later one is missing");
                    assert_eq!((checked.as_ref(), decode(&p).as_ref()), (Err(&e), Err(&e)), "picture {k}, bit {bit}");
                }
                if checked.is_ok() {
                    assert_eq!(decode(&p), Ok(()), "picture {k}, bit {bit}");
                    passed += 1;
                }
            }
        }
        assert!(passed > 5, "{passed}");
    }

    /// Both ways to write slices in one file, each from a key frame on.
    #[test]
    fn a_stream_may_change_between_cavlc_and_cabac() {
        let (cavlc, cabac) = (packets(CAVLC_INTER), packets(INTER));
        assert_eq!(check_h264(&[&cavlc[..], &cabac].concat()), Ok(16));
        assert_eq!(check_h264(&[&cabac[..], &cavlc, &cabac].concat()), Ok(24));
    }

    /// The set for CABAC comes in the middle of a group of pictures, and those behind it take from the
    /// CAVLC pictures before it, also through their references.
    #[test]
    fn pictures_behind_a_late_set_for_cabac_take_from_those_before_it() {
        let (cavlc, mut cabac) = (packets(ONE_GOP_CAVLC), packets(ONE_GOP_CABAC));
        let all = cavlc.len();
        assert_eq!((all, cabac.len()), (5, 4));
        let first = units(&cabac[0])[1].to_vec();
        let set = [&[0, 0, 0, 1][..], units(&cabac[0])[0]].concat();
        cabac[0] = [&[0, 0, 0, 1][..], &first].concat();
        for k in 1..all {
            // The slices behind the set in CABAC, or in CAVLC as before.
            for behind in [&cabac[k - 1..], &cavlc[k..]] {
                let mut good = [&cavlc[..k], behind].concat();
                good[k].splice(0..0, set.clone());
                assert_eq!((check_h264(&good), decode(&good)), (Ok(all), Ok(())), "set before picture {k}");
                // The first P is needed by all that follow. Its set stays when it carries that.
                let mut lost = good.clone();
                lost.remove(1);
                if k == 1 {
                    lost[1].splice(0..0, set.clone());
                }
                assert!(check_h264(&lost).is_err(), "set before picture {k}");
                // Damage to the header of a slice, before the set and behind it: what passes can be decoded.
                // (without its bit for CABAC the set would make this a file of which only headers are read)
                for at in 1..all {
                    let from = if at == k { set.len() } else { 0 };
                    for bit in 8 * from..8 * good[at].len().min(from + 16) {
                        let mut p = good.clone();
                        p[at][bit / 8] ^= 0x80 >> (bit % 8);
                        if check_h264(&p).is_ok() {
                            assert_eq!(decode(&p), Ok(()), "set before picture {k}, picture {at}, bit {bit}");
                        }
                    }
                }
            }
        }
    }

    /// A set for CABAC that no slice uses: the CAVLC slices are read to their end, too, wherever it is.
    #[test]
    fn cavlc_slices_are_read_with_a_set_for_cabac() {
        let good = packets(CAVLC_INTER);
        // Set 1 of sequence 0, then the bit for CABAC.
        let set = [0, 0, 0, 1, 0x68, 0x5b, 0x8e, 0x20];
        for k in 0..good.len() {
            let mut p = good.clone();
            p[k].splice(0..0, set);
            assert_eq!(check_h264(&p), Ok(good.len()), "set before picture {k}");
            // (the last slices of the others are shorter than what is read of a header)
            for at in [0, 1, 2, 4, 7] {
                let (mut cut, mut plain) = (p.clone(), good.clone());
                for p in [&mut cut[at], &mut plain[at]] {
                    p.truncate(p.len() - 1);
                }
                assert_eq!(check_h264(&plain), Ok(good.len()), "picture {at}");
                assert!(check_h264(&cut).is_err(), "set before picture {k}, picture {at} cut");
            }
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
