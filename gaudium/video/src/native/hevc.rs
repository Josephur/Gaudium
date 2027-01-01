//! HEVC on a decoder core. The core parses the slices; this side reads the parameter sets and the
//! start of the first slice header, works out picture order and the reference picture set (ITU-T
//! H.265, clause 8.3), and gives the core the reference frames and their order.

use std::sync::Arc;

use super::bits::{marked_damaged, payload, refuse_marked, units, Bits};
use super::mem::Span;
use super::picture::{Frame, Frames, Shape, Window, MAX_SIDE};
use super::regs::{self, base, hevc as f, Field, Regs};
use super::{Coded, Host, Look};
use crate::mp4::Mp4VideoTrack;
use crate::soft::hevc_header;
use crate::Colour;

const SLOTS: usize = 16;
/// The core never finishes a picture with a side of this many pixels or less (measured).
const SMALL: u32 = 32;
const HEADER: usize = 2048;
const MAX_TILES: usize = 20 * 22;
/// Tile sizes, then the scaling factors.
const TILE_BYTES: usize = (4 * MAX_TILES).next_multiple_of(128);
const SCALING_BYTES: usize = 16 + 6 * 16 + 12 * 64 + 2 * 64;
const TABLE_BYTES: usize = TILE_BYTES + SCALING_BYTES;

/// Default 8x8 scaling lists in scan order (table 7-6), intra then inter.
const DEFAULT_8X8: [[u8; 64]; 2] = [
    [
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21,
        24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54,
        54, 47, 65, 70, 65, 88, 88, 115,
    ],
    [
        16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20,
        24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41,
        41, 41, 54, 54, 54, 71, 71, 91,
    ],
];

/// Scaling lists by block size (4, 8, 16, 32) and matrix, in scan order, with the DC factors.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Scaling {
    pub lists: [[[u8; 64]; 6]; 4],
    pub dc: [[u8; 6]; 4],
}

impl Scaling {
    pub fn defaults() -> Self {
        let [a, b] = DEFAULT_8X8;
        let large = [a, a, a, b, b, b];
        Self { lists: [[[16; 64]; 6], large, large, large], dc: [[16; 6]; 4] }
    }

    fn read(b: &mut Bits) -> Result<Self, String> {
        let defaults = Self::defaults();
        let mut s = defaults.clone();
        for size in 0..4 {
            let step = if size == 3 { 3 } else { 1 };
            for m in (0..6).step_by(step) {
                if !b.flag()? {
                    let back = b.ue_max((m / step) as u32, "scaling list reference")? as usize * step;
                    if back == 0 {
                        s.lists[size][m] = defaults.lists[size][m];
                        s.dc[size][m] = 16;
                    } else {
                        s.lists[size][m] = s.lists[size][m - back];
                        s.dc[size][m] = s.dc[size][m - back];
                    }
                    continue;
                }
                let mut next = 8;
                if size > 1 {
                    next = 8 + b.se_in(-7, 247, "scaling DC")?;
                    s.dc[size][m] = next as u8;
                }
                for v in &mut s.lists[size][m][..if size == 0 { 16 } else { 64 }] {
                    next = (next + b.se_in(-128, 127, "scaling step")? + 256) % 256;
                    *v = next as u8;
                }
            }
        }
        Ok(s)
    }

    /// The block the core reads: DC factors, then every list column by column.
    fn table(&self) -> Vec<u8> {
        let mut t = Vec::with_capacity(SCALING_BYTES);
        t.extend(self.dc[2]);
        t.extend([self.dc[3][0], self.dc[3][3]]);
        t.resize(16, 0);
        for (size, lists) in self.lists.iter().enumerate() {
            let n: usize = if size == 0 { 4 } else { 8 };
            for l in lists.iter().step_by(if size == 3 { 3 } else { 1 }) {
                let at = t.len();
                t.resize(at + n * n, 0);
                for (v, (x, y)) in l.iter().zip(up_right(n)) {
                    t[at + n * x + y] = *v;
                }
            }
        }
        t
    }
}

/// Up-right diagonal scan of an n x n block (clause 6.5.3).
pub(crate) fn up_right(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..2 * n - 1).flat_map(move |d| (0..=d).map(move |x| (x, d - x)).filter(move |&(x, y)| x < n && y < n))
}

/// A short-term reference picture set: order distance and whether the current picture uses it,
/// nearest first, earlier pictures then later ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ShortSet {
    pub before: Vec<(i32, bool)>,
    pub after: Vec<(i32, bool)>,
}

impl ShortSet {
    /// Reads a set that may build on one of `sets`: in a slice on any of them, in the SPS only on
    /// the one before it.
    fn read(b: &mut Bits, sets: &[Self], in_slice: bool) -> Result<Self, String> {
        let from = if !sets.is_empty() && b.flag()? {
            let most = sets.len() as u32 - 1;
            let back = if in_slice { b.ue_max(most, "reference set distance")? as usize } else { 0 };
            Some(&sets[sets.len() - 1 - back])
        } else {
            None
        };
        let mut s = Self::default();
        if let Some(r) = from {
            let sign = b.flag()?;
            let delta = 1 + b.ue_max(32767, "reference set step")? as i32;
            let delta = if sign { -delta } else { delta };
            let old: Vec<i32> = r.before.iter().chain(&r.after).map(|e| e.0).chain([0]).collect();
            let mut new = Vec::new();
            for d in old {
                let used = b.flag()?;
                if used || b.flag()? {
                    new.push((d + delta, used));
                }
            }
            new.sort_by_key(|e| e.0);
            s.before = new.iter().rev().filter(|e| e.0 < 0).copied().collect();
            s.after = new.iter().filter(|e| e.0 > 0).copied().collect();
        } else {
            let n = [b.ue_max(16, "reference set size")?, b.ue_max(16, "reference set size")?];
            for (list, n, sign) in [(&mut s.before, n[0], -1), (&mut s.after, n[1], 1)] {
                let mut d = 0;
                for _ in 0..n {
                    d += sign * (1 + b.ue_max(32767, "reference set step")? as i32);
                    list.push((d, b.flag()?));
                }
            }
        }
        if s.before.len() + s.after.len() > SLOTS {
            return Err("reference set is too large".into());
        }
        Ok(s)
    }
}

/// Blocks whose samples are stored as they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Raw {
    /// Bits of a luma and of a chroma sample.
    pub depth: [u32; 2],
    /// Smallest and largest coding block, as powers of two.
    pub sizes: [u32; 2],
    /// No filter changes their samples.
    pub unfiltered: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sps {
    pub profile: u32,
    pub width: u32,
    pub height: u32,
    pub window: Window,
    /// Bits of a luma and of a chroma sample.
    pub depth: [u32; 2],
    pub poc_len: u32,
    pub reorder: usize,
    pub min_cb: u32,
    pub ctb: u32,
    pub min_tb: u32,
    pub max_tb: u32,
    pub inter_depth: u32,
    pub intra_depth: u32,
    pub scaling: Option<Scaling>,
    pub amp: bool,
    pub sao: bool,
    pub raw: Option<Raw>,
    pub sets: Vec<ShortSet>,
    /// Order bits and use of the long-term pictures a slice can name by number.
    pub long: Option<Vec<(u32, bool)>>,
    pub temporal_mvp: bool,
    pub strong_intra: bool,
    pub colour: Colour,
    /// The stream has no temporal layers.
    one_layer: bool,
}

impl Sps {
    pub fn read(b: &mut Bits) -> Result<(usize, Self), String> {
        b.skip(4)?;
        let sub_layers = b.u(3)?;
        b.skip(1 + 3)?;
        let profile = b.u(5)?;
        b.skip(80 + 8)?;
        let mut present = Vec::new();
        for _ in 0..sub_layers {
            present.push((b.flag()?, b.flag()?));
        }
        if sub_layers > 0 {
            b.skip(2 * (8 - sub_layers))?;
        }
        for (profile, level) in present {
            b.skip(88 * u32::from(profile) + 8 * u32::from(level))?;
        }
        let id = b.ue_max(15, "SPS number")? as usize;
        let chroma = b.ue_max(3, "chroma format")?;
        if chroma != 1 {
            return Err("HEVC with other than 4:2:0 chroma".into());
        }
        let (width, height) = (b.ue_max(MAX_SIDE, "width")?, b.ue_max(MAX_SIDE, "height")?);
        let mut crop = [0; 4];
        if b.flag()? {
            for c in &mut crop {
                *c = b.ue_max(MAX_SIDE, "crop")? * 2;
            }
        }
        let [l, r, t, u] = crop;
        if l + r + 2 > width || t + u + 2 > height {
            return Err("crop leaves no picture".into());
        }
        // The output unit starts at even positions.
        let window = Window { x: l & !1, y: t & !1, width: width - r - (l & !1), height: height - u - (t & !1) };
        let depth = [8 + b.ue_max(8, "bit depth")?, 8 + b.ue_max(8, "bit depth")?];
        if depth.iter().any(|&d| d > 10) {
            return Err("HEVC with more than 10 bits".into());
        }
        let poc_len = 4 + b.ue_max(12, "picture order length")?;
        let all = b.flag()?;
        let mut reorder = 0;
        for _ in if all { 0 } else { sub_layers }..=sub_layers {
            b.ue_max(15, "picture buffer")?;
            reorder = b.ue_max(15, "reordered pictures")? as usize;
            b.ue()?;
        }
        let min_cb = 3 + b.ue_max(3, "coding block")?;
        let ctb = min_cb + b.ue_max(3, "coding block")?;
        let min_tb = 2 + b.ue_max(3, "transform block")?;
        let max_tb = min_tb + b.ue_max(3, "transform block")?;
        let inter_depth = b.ue_max(4, "transform depth")?;
        let intra_depth = b.ue_max(4, "transform depth")?;
        if !(4..=6).contains(&ctb) || max_tb > ctb.min(5) || min_tb >= min_cb || width % (1 << min_cb) != 0 || height % (1 << min_cb) != 0 {
            return Err("HEVC block sizes do not fit the picture".into());
        }
        let mut scaling = None;
        if b.flag()? {
            scaling = Some(if b.flag()? { Scaling::read(b)? } else { Scaling::defaults() });
        }
        let amp = b.flag()?;
        let sao = b.flag()?;
        let mut raw = None;
        if b.flag()? {
            let depths = [1 + b.u(4)?, 1 + b.u(4)?];
            let least = 3 + b.ue_max(2, "size of raw blocks")?;
            let r = Raw { depth: depths, sizes: [least, least + b.ue_max(2, "size of raw blocks")?], unfiltered: b.flag()? };
            if depths[0] > depth[0] || depths[1] > depth[1] || r.sizes[1] > ctb.min(5) {
                return Err("HEVC with raw blocks that do not fit".into());
            }
            raw = Some(r);
        }
        let mut sets = Vec::new();
        for _ in 0..b.ue_max(64, "reference sets")? {
            sets.push(ShortSet::read(b, &sets, false)?);
        }
        let mut long = None;
        if b.flag()? {
            let mut l = Vec::new();
            for _ in 0..b.ue_max(32, "long-term pictures")? {
                l.push((b.u(poc_len)?, b.flag()?));
            }
            long = Some(l);
        }
        let mut s = Self {
            profile,
            width,
            height,
            window,
            depth,
            poc_len,
            reorder,
            min_cb,
            ctb,
            min_tb,
            max_tb,
            inter_depth,
            intra_depth,
            scaling,
            amp,
            sao,
            raw,
            sets,
            long,
            temporal_mvp: b.flag()?,
            strong_intra: b.flag()?,
            colour: Colour::VIDEO,
            one_layer: sub_layers == 0,
        };
        if b.flag()? {
            s.colour = b.video_signal()?;
            if b.flag()? {
                b.ue_max(5, "chroma position")?;
                b.ue_max(5, "chroma position")?;
            }
            b.skip(1)?;
            if b.flag()? {
                return Err("interlaced HEVC (its pictures are fields)".into());
            }
        }
        Ok((id, s))
    }

    /// What only the processor takes. `None` when a decoder core may have the stream.
    fn for_card(&self) -> Option<String> {
        if self.depth[0] != self.depth[1] {
            return Some("HEVC with unequal bit depths".into());
        }
        self.raw.map(|_| "HEVC with PCM blocks".into())
    }

    fn shape(&self) -> Shape {
        let motion = self.width.div_ceil(64) as usize * self.height.div_ceil(64) as usize * 256;
        Shape { width: self.width.next_multiple_of(8), height: self.height.next_multiple_of(8), depth: self.depth[0], motion }
    }

    /// Whether no other picture refers to this one: the lowest layer, marked so.
    pub fn unused(&self, h: &Slice) -> bool {
        self.one_layer && h.kind < 16 && h.kind % 2 == 0
    }

    pub fn ctbs(&self) -> (u32, u32) {
        (self.width.div_ceil(1 << self.ctb), self.height.div_ceil(1 << self.ctb))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tiles {
    One,
    Even(u32, u32),
    Sizes(Vec<u32>, Vec<u32>),
}

impl Tiles {
    /// Where in the stream the block comes that has number `at` in rows over the picture.
    fn in_stream(&self, (w, h): (u32, u32), at: u32) -> Result<u32, String> {
        let (cols, rows) = self.sizes((w, h))?;
        // The start and size of the tile that holds a column or row.
        let around = |sizes: &[u32], v: u32| {
            let mut from = 0;
            for n in sizes {
                if v < from + n {
                    return Ok((from, *n));
                }
                from += n;
            }
            Err("damaged HEVC: a slice outside of the picture".to_string())
        };
        let ((x, wide), (y, high)) = (around(&cols, at % w)?, around(&rows, at / w)?);
        Ok(y * w + x * high + (at / w - y) * wide + at % w - x)
    }

    /// Column widths and row heights in coding tree blocks (clause 6.5.1).
    // TODO(proof #1217): the sizes are positive and add up to the picture.
    pub fn sizes(&self, (w, h): (u32, u32)) -> Result<(Vec<u32>, Vec<u32>), String> {
        let even = |n: u32, of: u32| (0..n).map(|i| (i + 1) * of / n - i * of / n).collect::<Vec<_>>();
        let rest = |v: &[u32], of: u32| {
            let used: u32 = v.iter().sum();
            of.checked_sub(used).filter(|&l| l > 0).map(|l| v.iter().copied().chain([l]).collect::<Vec<_>>())
        };
        let r = match self {
            Self::One => Some((vec![w], vec![h])),
            Self::Even(c, r) if *c <= w && *r <= h => Some((even(*c, w), even(*r, h))),
            Self::Even(..) => None,
            Self::Sizes(c, r) => rest(c, w).zip(rest(r, h)),
        };
        r.ok_or_else(|| "tiles do not fit the picture".into())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Pps {
    pub sps: usize,
    pub dependent: bool,
    pub output_flag: bool,
    pub extra_bits: u32,
    pub sign_hiding: bool,
    pub cabac_init: bool,
    pub refs: [u32; 2],
    pub init_qp: i32,
    pub const_intra: bool,
    pub transform_skip: bool,
    pub cu_qp_delta: Option<u32>,
    pub chroma_qp: [i32; 2],
    pub slice_chroma_qp: bool,
    pub weight_pred: bool,
    pub weight_bipred: bool,
    pub bypass: bool,
    pub tiles: Tiles,
    pub entropy_sync: bool,
    pub filter_tile_edges: bool,
    pub filter_slice_edges: bool,
    pub filter_control: bool,
    pub filter_override: bool,
    pub filter_off: bool,
    pub beta_tc: [i32; 2],
    pub scaling: Option<Scaling>,
    pub list_change: bool,
    pub parallel_merge: u32,
    pub header_extension: bool,
}

impl Pps {
    pub fn read(b: &mut Bits) -> Result<(usize, Self), String> {
        let id = b.ue_max(63, "PPS number")? as usize;
        let mut p = Self {
            sps: b.ue_max(15, "SPS number")? as usize,
            dependent: b.flag()?,
            output_flag: b.flag()?,
            extra_bits: b.u(3)?,
            sign_hiding: b.flag()?,
            cabac_init: b.flag()?,
            refs: [1 + b.ue_max(14, "references")?, 1 + b.ue_max(14, "references")?],
            init_qp: 26 + b.se_in(-38, 25, "start QP")?,
            const_intra: b.flag()?,
            transform_skip: b.flag()?,
            cu_qp_delta: if b.flag()? { Some(b.ue_max(3, "QP delta depth")?) } else { None },
            chroma_qp: [b.se_in(-12, 12, "chroma QP offset")?, b.se_in(-12, 12, "chroma QP offset")?],
            slice_chroma_qp: b.flag()?,
            weight_pred: b.flag()?,
            weight_bipred: b.flag()?,
            bypass: b.flag()?,
            tiles: Tiles::One,
            entropy_sync: false,
            filter_tile_edges: true,
            filter_slice_edges: false,
            filter_control: false,
            filter_override: false,
            filter_off: false,
            beta_tc: [0; 2],
            scaling: None,
            list_change: false,
            parallel_merge: 2,
            header_extension: false,
        };
        let tiles = b.flag()?;
        p.entropy_sync = b.flag()?;
        if tiles {
            let (c, r) = (1 + b.ue_max(19, "tile columns")?, 1 + b.ue_max(21, "tile rows")?);
            p.tiles = if b.flag()? {
                Tiles::Even(c, r)
            } else {
                let mut read = |n: u32| (1..n).map(|_| Ok(1 + b.ue_max(1023, "tile size")?)).collect::<Result<Vec<_>, String>>();
                Tiles::Sizes(read(c)?, read(r)?)
            };
            p.filter_tile_edges = b.flag()?;
        }
        p.filter_slice_edges = b.flag()?;
        if b.flag()? {
            p.filter_control = true;
            p.filter_override = b.flag()?;
            p.filter_off = b.flag()?;
            if !p.filter_off {
                p.beta_tc = [b.se_in(-6, 6, "filter offset")?, b.se_in(-6, 6, "filter offset")?];
            }
        }
        if b.flag()? {
            p.scaling = Some(Scaling::read(b)?);
        }
        p.list_change = b.flag()?;
        p.parallel_merge = 2 + b.ue_max(4, "merge level")?;
        p.header_extension = b.flag()?;
        Ok((id, p))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Slice {
    pub pps: usize,
    pub kind: u8,
    /// 0 for B, 1 for P, 2 for I.
    pub predicts: u32,
    pub temporal_id: u8,
    pub shown: bool,
    pub poc_lsb: i32,
    pub set: ShortSet,
    /// Order (whole, or only its low bits) and use of the long-term references.
    pub long: Vec<(i32, bool, bool)>,
    /// Bits from the output flag to the end of the reference set; the core reads around them.
    skip: u32,
    /// The unit before it ends a sequence.
    pub restart: bool,
}

impl Slice {
    pub fn idr(&self) -> bool {
        matches!(self.kind, 19 | 20)
    }

    /// Whether two slices say the same where all slices of a picture must.
    pub fn same_picture(&self, other: &Self) -> bool {
        let common = |s: &Self| (s.pps, s.kind, s.temporal_id, s.shown, s.poc_lsb, s.skip);
        common(self) == common(other) && self.set == other.set && self.long == other.long
    }

    pub fn random_access(&self) -> bool {
        (16..=23).contains(&self.kind)
    }

    /// Reads the first slice of a picture; `None` when the unit continues one.
    fn first(unit: &[u8], sets: &Sets) -> Result<Option<Self>, String> {
        let kind = unit[0] >> 1 & 63;
        let b = &mut Bits::new(unit.get(2..).ok_or("empty slice")?, HEADER);
        if !b.flag()? {
            return Ok(None);
        }
        if (16..=23).contains(&kind) {
            b.skip(1)?;
        }
        let id = b.ue_max(63, "PPS number")? as usize;
        let (p, s) = sets.of(id)?;
        Self::read(b, [unit[0], unit[1]], id, p, s).map(Some)
    }

    /// Reads the part of a header that all slices of a picture share, from the reserved bits to the
    /// reference set. `start`: the two bytes of the unit header.
    pub fn read(b: &mut Bits, start: [u8; 2], pps: usize, p: &Pps, s: &Sps) -> Result<Self, String> {
        b.skip(p.extra_bits)?;
        let predicts = b.ue_max(2, "slice type")?;
        let at = b.pos();
        let shown = !p.output_flag || b.flag()?;
        let mut h = Self {
            pps,
            kind: start[0] >> 1 & 63,
            predicts,
            temporal_id: (start[1] & 7).saturating_sub(1),
            shown,
            poc_lsb: 0,
            set: ShortSet::default(),
            long: Vec::new(),
            skip: (b.pos() - at) as u32,
            restart: false,
        };
        if h.idr() {
            return Ok(h);
        }
        h.poc_lsb = b.u(s.poc_len)? as i32;
        if b.flag()? {
            let bits = if s.sets.len() > 1 { usize::BITS - (s.sets.len() - 1).leading_zeros() } else { 0 };
            let i = b.u(bits)? as usize;
            h.set = s.sets.get(i).ok_or("slice names a missing reference set")?.clone();
        } else {
            h.set = ShortSet::read(b, &s.sets, true)?;
        }
        if let Some(table) = &s.long {
            let named = if table.is_empty() { 0 } else { b.ue_max(32, "long-term pictures")? };
            let sent = b.ue_max(32, "long-term pictures")?;
            let bits = if table.len() > 1 { usize::BITS - (table.len() - 1).leading_zeros() } else { 0 };
            let mut cycle = 0i32;
            for i in 0..named + sent {
                let (lsb, used) = if i < named {
                    *table.get(b.u(bits)? as usize).ok_or("slice names a missing long-term picture")?
                } else {
                    (b.u(s.poc_len)?, b.flag()?)
                };
                let whole = b.flag()?;
                if i == 0 || i == named {
                    cycle = 0;
                }
                if whole {
                    cycle = cycle.wrapping_add(b.ue_max(1 << 28, "picture order cycle")? as i32);
                }
                // Turned into the whole order below, once the order of this picture is known.
                h.long.push((if whole { (cycle << s.poc_len).wrapping_neg().wrapping_add(lsb as i32) } else { lsb as i32 }, whole, used));
            }
            if h.long.len() > SLOTS {
                return Err("reference set is too large".into());
            }
        }
        h.skip = (b.pos() - at) as u32;
        Ok(h)
    }
}

/// The units of a packet that a decoder reads: those of the lowest layer.
fn base_layer(packet: &[u8]) -> impl Iterator<Item = &[u8]> {
    units(packet).into_iter().filter(|u| u.len() > 1 && u[0] & 1 == 0 && u[1] >> 3 == 0)
}

/// The first byte of the picture that [`Sets::read`] finds in a packet.
pub(super) fn picture_head(packet: &[u8]) -> Option<u8> {
    base_layer(packet).filter(|u| u.len() > 2).map(|u| u[0]).find(|b| matches!(b >> 1 & 63, 0..=9 | 16..=21))
}

/// The parameter sets of a stream.
pub(crate) struct Sets {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    /// The next picture starts a new sequence.
    ended: bool,
}

impl Sets {
    pub fn new() -> Self {
        Self { sps: vec![None; 16], pps: vec![None; 64], ended: false }
    }

    /// The parameter sets that a slice names, if they are of a kind that is decoded here.
    // TODO(proof #1217): no picture is decoded with a sequence of another profile.
    pub fn of(&self, pps: usize) -> Result<(&Pps, &Sps), String> {
        let p = self.pps.get(pps).and_then(Option::as_ref).ok_or("slice names a missing PPS")?;
        let s = self.sps[p.sps].as_ref().ok_or("slice names a missing SPS")?;
        if s.profile > 3 {
            return Err("HEVC of another profile than Main and Main 10".into());
        }
        Ok((p, s))
    }

    /// Takes the parameter sets of an access unit. Gives the header of its first slice and all slices.
    pub fn read<'a>(&mut self, packet: &'a [u8]) -> Result<Option<(Slice, Vec<&'a [u8]>)>, String> {
        let mut slices: Vec<&[u8]> = Vec::new();
        let mut first: Option<Slice> = None;
        for u in base_layer(packet) {
            match u[0] >> 1 & 63 {
                // (The end of a sequence is a header and nothing else.)
                36 | 37 => self.ended = true,
                _ if u.len() == 2 => {}
                33 => {
                    let (id, s) = Sps::read(&mut Bits::new(&u[2..], usize::MAX))?;
                    self.sps[id] = Some(s);
                }
                34 => {
                    let (id, p) = Pps::read(&mut Bits::new(&u[2..], usize::MAX))?;
                    self.pps[id] = Some(p);
                }
                0..=9 | 16..=21 => {
                    if let Some(mut h) = Slice::first(u, self)? {
                        if first.is_some() {
                            return Err("two pictures in one packet".into());
                        }
                        h.restart = std::mem::take(&mut self.ended);
                        first = Some(h);
                    } else if first.is_none() {
                        return Err("a picture without its first slice".into());
                    }
                    slices.push(u);
                }
                _ => {}
            }
        }
        Ok(first.map(|h| (h, slices)))
    }
}

/// Looks at every slice of a picture before a core or the processor decodes it: the headers must be
/// whole and agree with the first one, the slices must come in order, and every reference that the
/// picture uses must be there. `first` is the header as it was read, `near` the references.
// TODO(proof #1217): no picture is decoded that uses a missing reference, or whose slices
// contradict each other.
fn check(sets: &Sets, first: &Slice, near: &[Vec<Named>; 2], units: &[&[u8]]) -> Result<(), String> {
    let (p, s) = sets.of(first.pps)?;
    if near.iter().flatten().any(|n| n.0.is_none()) {
        return Err("a picture that is needed for a later one is missing".into());
    }
    let mut next = 0;
    let mut temporal = None;
    for u in units {
        // (what makes a header longer in the stream than in the payload is at most half of it)
        let start = u.get(2..).ok_or("empty slice")?;
        let segment = hevc_header::read(&payload(&start[..start.len().min(2 * hevc_header::MOST)])?, [u[0], u[1]], sets)?;
        let at = p.tiles.in_stream(s.ctbs(), segment.first as u32)?;
        if at < next || next == 0 && at > 0 {
            return Err("damaged HEVC: a slice is missing or out of order".into());
        }
        next = at + 1;
        let Some(h) = segment.header else {
            if temporal.is_none() {
                return Err("damaged HEVC: a slice goes on that never began".into());
            }
            continue;
        };
        if !h.start.same_picture(first) || *temporal.get_or_insert(h.temporal) != h.temporal {
            return Err("damaged HEVC: the slices of a picture do not agree".into());
        }
        if h.start.predicts != 2 && near[0].is_empty() {
            return Err("a picture that is needed for a later one is missing".into());
        }
    }
    Ok(())
}

/// A picture that later ones may refer to.
#[derive(Clone)]
pub(crate) struct Ref<F> {
    pub frame: F,
    pub poc: i32,
    pub long: bool,
}

/// What a picture means for the ones around it.
pub(crate) struct Turn {
    pub poc: i32,
    /// Nothing before it is referred to.
    pub entry: bool,
}

/// A reference that a slice can use: its slot, or `None` when the picture is not there, its order, and
/// whether it is a long-term one.
pub(crate) type Named = (Option<usize>, i32, bool);

/// The pictures that later ones may refer to, and the state that picture order needs.
pub(crate) struct Dpb<F> {
    pub slots: [Option<Ref<F>>; SLOTS],
    prev_poc: i32,
    /// Pictures that lean on what came before the last entry point are left out.
    skip_leading: bool,
    started: bool,
    /// The parameters of the sequence, which only an entry point may change.
    sequence: Option<Sps>,
}

impl<F: Clone> Dpb<F> {
    pub fn new() -> Self {
        Self { slots: std::array::from_fn(|_| None), prev_poc: 0, skip_leading: false, started: false, sequence: None }
    }

    /// Everything between a packet and its first block, for the core and the processor alike: what the
    /// picture means, and the references it uses, after [`check`]. `None` when it cannot be decoded and is
    /// not meant to be shown.
    pub fn next(&mut self, sets: &Sets, h: &Slice, units: &[&[u8]]) -> Result<Option<(Turn, [Vec<Named>; 2])>, String> {
        let s = sets.of(h.pps)?.1;
        let Some(turn) = self.begin(s, h)? else { return Ok(None) };
        let near = self.references(s, h, turn.poc);
        check(sets, h, &near, units)?;
        Ok(Some((turn, near)))
    }

    /// Prepares for the next picture.
    fn begin(&mut self, s: &Sps, h: &Slice) -> Result<Option<Turn>, String> {
        self.started &= !h.restart;
        let entry = h.random_access() && (!self.started || h.kind != 21);
        if entry {
            self.slots = std::array::from_fn(|_| None);
            self.skip_leading = true;
            self.started = true;
            self.sequence = Some(s.clone());
        } else if h.random_access() {
            self.skip_leading = false;
        }
        if !self.started {
            return Err("the stream does not start with a key frame".into());
        }
        if self.sequence.as_ref() != Some(s) {
            return Err("damaged HEVC: the parameters change inside a sequence".into());
        }
        if self.skip_leading && matches!(h.kind, 8 | 9) {
            return Ok(None);
        }
        Ok(Some(Turn { poc: self.order(s, h, entry), entry }))
    }

    /// Keeps a finished picture.
    pub fn finish(&mut self, frame: F, poc: i32) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.is_none()) {
            *s = Some(Ref { frame, poc, long: false });
        }
    }

    /// Order of the current picture (clause 8.3.1).
    fn order(&mut self, s: &Sps, h: &Slice, entry: bool) -> i32 {
        let max = 1i32 << s.poc_len;
        let (prev_lsb, prev_msb) = (self.prev_poc & (max - 1), self.prev_poc & !(max - 1));
        let msb = if entry {
            0
        } else if h.poc_lsb < prev_lsb && prev_lsb - h.poc_lsb >= max / 2 {
            prev_msb.wrapping_add(max)
        } else if h.poc_lsb > prev_lsb && h.poc_lsb - prev_lsb > max / 2 {
            prev_msb.wrapping_sub(max)
        } else {
            prev_msb
        };
        let poc = msb.wrapping_add(h.poc_lsb);
        // Pictures that others in the same layer do not use, and leading ones, do not count.
        if h.temporal_id == 0 && !(6..=9).contains(&h.kind) && !(h.kind < 16 && h.kind % 2 == 0) {
            self.prev_poc = poc;
        }
        poc
    }

    /// Applies the reference picture set (clause 8.3.2): drops what it does not name, and returns the
    /// pictures that this one uses, for list 0 and list 1.
    fn references(&mut self, s: &Sps, h: &Slice, poc: i32) -> [Vec<Named>; 2] {
        let mask = (1i32 << s.poc_len) - 1;
        let find = |slots: &[Option<Ref<F>>; SLOTS], want: i32, low: bool| {
            slots.iter().position(|r| r.as_ref().is_some_and(|r| if low { r.poc & mask == want } else { r.poc == want }))
        };
        let mut keep = [false; SLOTS];
        let [mut before, mut after, mut long]: [Vec<Named>; 3] = Default::default();
        for (value, whole, used) in &h.long {
            let want = if *whole { (poc & !mask).wrapping_add(*value) } else { *value };
            let slot = find(&self.slots, want, !whole);
            if let Some(i) = slot {
                keep[i] = true;
                if let Some(r) = &mut self.slots[i] {
                    r.long = true;
                }
            }
            if *used {
                long.push((slot, slot.and_then(|i| self.slots[i].as_ref()).map_or(want, |r| r.poc), true));
            }
        }
        for (set, list) in [(&h.set.before, &mut before), (&h.set.after, &mut after)] {
            for (d, used) in set {
                let want = poc.wrapping_add(*d);
                let slot = find(&self.slots, want, false).filter(|&i| !keep[i]);
                if let Some(i) = slot {
                    keep[i] = true;
                }
                if *used {
                    list.push((slot, want, false));
                }
            }
        }
        for (slot, keep) in self.slots.iter_mut().zip(keep) {
            if !keep {
                *slot = None;
            }
        }
        [[&before[..], &after, &long].concat(), [&after[..], &before, &long].concat()]
    }
}

/// Whether a file's video is one that a core takes: no unit is [`marked_damaged`], no parameter set asks
/// for what only the processor does, and no picture is too small.
// TODO(proof #1217): false for every track of which `refuse_marked` refuses a packet.
pub(crate) fn for_card(track: &Mp4VideoTrack, file: &[u8]) -> bool {
    let fits = |u: &[u8]| {
        !marked_damaged(u)
            && (u.first().is_none_or(|b| b >> 1 & 63 != 33)
                || u.len() > 2
                    && Sps::read(&mut Bits::new(&u[2..], usize::MAX))
                        .is_ok_and(|(_, s)| s.for_card().is_none() && s.shape().check("HEVC", SMALL, None).is_ok()))
    };
    [&track.params.vps, &track.params.sps, &track.params.pps].into_iter().flatten().all(|u| fits(u))
        && (0..track.samples.len()).all(|i| track.units(i, file).is_ok_and(|mut units| units.all(|u| u.is_ok_and(fits))))
}

/// State of one HEVC stream.
pub(super) struct Stream {
    sets: Sets,
    frames: Option<Frames>,
    dpb: Dpb<Arc<Frame>>,
}

impl Stream {
    pub fn new() -> Self {
        Self { sets: Sets::new(), frames: None, dpb: Dpb::new() }
    }

    /// Decodes one access unit.
    pub fn decode(&mut self, host: &mut Host, packet: &[u8]) -> Result<Option<Coded>, String> {
        refuse_marked(packet)?;
        let Some((h, slices)) = self.sets.read(packet)? else { return Ok(None) };
        let (pps, sps) = self.sets.of(h.pps)?;
        let (pps, sps) = (pps.clone(), sps.clone());
        if let Some(why) = sps.for_card() {
            return Err(format!("{why} is only for the processor (--vdec-cpu-hevc)"));
        }
        let Some((Turn { poc, entry }, near)) = self.dpb.next(&self.sets, &h, &slices)? else { return Ok(None) };
        let shape = sps.shape();
        if self.frames.as_ref().is_none_or(|f| *f.shape() != shape) {
            if !entry {
                return Err("the picture size changes inside a sequence".into());
            }
            host.check_size(&shape, "HEVC", SMALL)?;
            self.frames = Some(Frames::new(shape));
        }
        let lists = near.map(|l| l.iter().filter_map(|n| n.0).collect::<Vec<_>>());
        let out = self.frames.as_mut().unwrap().take(host.mem())?;
        // Pictures of the lowest layer that the stream marks as unused by others.
        if !host.wanted && sps.unused(&h) {
            return Ok(None);
        }
        let stream = host.stream(slices.iter().copied())?;
        let mut r = self.regs(&sps, &pps, &h, poc, &out, stream, &lists)?;
        self.tables(host, &sps, &pps, &mut r)?;
        let pack = out.packer(shape.height, false, [9, 10])?;
        let look = Look { win: sps.window, depth: sps.depth[0], grey: false, colour: sps.colour };
        let frame = host.run(&mut r, look, Some(&pack))?;
        self.dpb.finish(out, poc);
        Ok(Some(Coded { frame: frame.filter(|_| h.shown), order: poc, first: entry, restart_after: false, reorder: sps.reorder }))
    }

    #[allow(clippy::too_many_arguments)]
    fn regs(&self, s: &Sps, p: &Pps, h: &Slice, poc: i32, out: &Frame, stream: Span, lists: &[Vec<usize>; 2]) -> Result<Regs, String> {
        let mut r = Regs::new();
        regs::common(&mut r);
        r.set(regs::DEC_MODE, 12);
        r.flag(regs::L2_SHAPER, true);
        r.flag(regs::WRITE_MVS, true);
        r.flag(regs::FILTERING_DIS, p.filter_off);
        r.set(regs::WIDTH_IN_CBS, s.width >> s.min_cb);
        r.set(regs::HEIGHT_IN_CBS, s.height >> s.min_cb);
        r.set(regs::REF_FRAMES, lists[0].len().max(1) as u32);
        r.set_signed(regs::CH_QP_OFFSET, p.chroma_qp[0]);
        r.set_signed(regs::CH_QP_OFFSET2, p.chroma_qp[1]);
        r.flag(regs::SCALING_LIST, s.scaling.is_some());
        r.flag(f::CU_QP_DELTA, p.cu_qp_delta.is_some());
        r.set(f::CU_QP_DELTA_DEPTH, p.cu_qp_delta.unwrap_or(0));
        r.flag(f::TEMPORAL_MVP, s.temporal_mvp && !h.idr());
        r.flag(f::SIGN_HIDING, p.sign_hiding);
        r.set_signed(f::BETA_OFFSET, p.beta_tc[0]);
        r.set_signed(f::TC_OFFSET, p.beta_tc[1]);
        r.set(f::EXTRA_BITS, p.extra_bits);
        r.flag(f::HEADER_EXTENSION, p.header_extension);
        r.flag(f::CABAC_INIT, p.cabac_init);
        r.flag(f::FILTER_OVERRIDE, p.filter_override);
        r.flag(f::DEPENDENT_SLICES, p.dependent);
        r.flag(f::SLICE_CHROMA_QP, p.slice_chroma_qp);
        r.flag(f::SAO, s.sao);
        r.flag(f::AMP, s.amp);
        r.flag(f::STRONG_INTRA, s.strong_intra);
        r.flag(f::WEIGHT_PRED, p.weight_pred);
        r.flag(f::WEIGHT_BIPRED, p.weight_bipred);
        r.set(regs::DEPTH_Y, s.depth[0] - 8);
        r.set(regs::DEPTH_C, s.depth[1] - 8);
        r.flag(f::ENTRY, h.random_access());
        r.flag(f::FILTER_TILE_EDGES, p.filter_tile_edges);
        r.flag(f::FILTER_SLICE_EDGES, p.filter_slice_edges);
        r.flag(f::FILTER_CONTROL, p.filter_control);
        r.flag(f::CONST_INTRA, p.const_intra);
        r.set(regs::HDR_SKIP_LENGTH, h.skip);
        r.set(regs::REFIDX0_ACTIVE, p.refs[0]);
        r.set(regs::REFIDX1_ACTIVE, p.refs[1]);
        r.flag(f::ENTROPY_SYNC, p.entropy_sync);
        r.flag(f::LIST_CHANGE, p.list_change);
        r.flag(f::BYPASS, p.bypass);
        r.flag(f::TRANSFORM_SKIP, p.transform_skip);
        r.set(regs::MAX_CB_SIZE, s.ctb);
        r.set(regs::MIN_CB_SIZE, s.min_cb);
        r.set(f::PARALLEL_MERGE, p.parallel_merge);
        r.set(f::INTER_DEPTH, s.inter_depth);
        r.set(f::INTRA_DEPTH, s.intra_depth);
        r.set(f::MAX_TB, s.max_tb);
        r.set(f::MIN_TB, s.min_tb);
        r.set_signed(regs::INIT_QP, p.init_qp);
        r.flag(regs::START_CODE, true);
        r.word(20, s.width / 4 << 16 | s.height / 4);
        r.flag(f::PARTIAL_X, s.width % (1 << s.ctb) != 0);
        r.flag(f::PARTIAL_Y, s.height % (1 << s.ctb) != 0);
        r.set(regs::APF_THRESHOLD, 8);
        r.flag(regs::WR_4K_DIS, true);
        r.word(394, 0x0101_0000);
        r.set(regs::PP_IN_FORMAT, 1);
        r.word(regs::STREAM_LEN, stream.len() as u32);
        r.word(regs::STREAM_BUF_LEN, stream.len() as u32 + 1);
        r.addr(base::STREAM, stream);
        // The lists go round until all sixteen places are filled.
        for (k, l) in lists.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
            for i in 0..16 {
                r.set(Field((14 + i / 3) as u16, (10 * (i % 3) + 5 * k) as u8, 5), l[i % l.len()] as u32);
            }
        }
        out.as_output(&mut r)?;
        // A slot without a picture points at one the core may read, so that a damaged stream
        // cannot send it anywhere else.
        let spare = self.dpb.slots.iter().flatten().next().map_or(out, |d| &*d.frame);
        let mut long = 0u32;
        for (i, slot) in self.dpb.slots.iter().enumerate() {
            slot.as_ref().map_or(spare, |d| &*d.frame).as_reference(&mut r, i)?;
            if let Some(d) = slot {
                long |= u32::from(d.long) << (15 - i);
                let away = poc.wrapping_sub(d.poc).clamp(-128, 127);
                r.set(Field((46 + i / 4) as u16, (24 - 8 * (i % 4)) as u8, 8), away as u32 & 0xff);
            }
        }
        r.word(38, long);
        Ok(r)
    }

    /// Tile sizes and scaling factors, and the memory that filtering across tile columns needs.
    fn tables(&self, host: &mut Host, s: &Sps, p: &Pps, r: &mut Regs) -> Result<(), String> {
        let (cols, rows) = p.tiles.sizes(s.ctbs())?;
        r.flag(f::TILES, p.tiles != Tiles::One);
        r.set(f::TILE_COLS, cols.len() as u32);
        r.set(f::TILE_ROWS, rows.len() as u32);
        let mem = host.tables(TABLE_BYTES)?;
        let mut at = 0;
        for h in &rows {
            for w in &cols {
                mem.bytes_mut()[at..at + 2].copy_from_slice(&(*w as u16).to_le_bytes());
                mem.bytes_mut()[at + 2..at + 4].copy_from_slice(&(*h as u16).to_le_bytes());
                at += 4;
            }
        }
        r.addr(base::TILES, mem.span(0, TILE_BYTES)?);
        if s.scaling.is_some() {
            let t = p.scaling.as_ref().or(s.scaling.as_ref()).unwrap().table();
            mem.bytes_mut()[TILE_BYTES..TILE_BYTES + t.len()].copy_from_slice(&t);
            r.addr(base::SCALING, mem.span(TILE_BYTES, SCALING_BYTES)?);
        }
        if cols.len() > 1 {
            let lines = s.height.next_multiple_of(64) as usize * (cols.len() - 1);
            for (reg, span) in [base::TILE_EDGE_FILTER, base::TILE_EDGE_SAO, base::TILE_EDGE_STATE].into_iter().zip(host.edges(128 * lines)?) {
                r.addr(reg, span);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits written as text, ready to read.
    fn bits(s: &str) -> Bits {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let b: Vec<u8> = s.as_bytes().chunks(8).map(|c| c.iter().enumerate().fold(0, |v, (i, &b)| v | (b - b'0') << (7 - i))).collect();
        Bits::new(&b, usize::MAX)
    }

    #[test]
    fn a_card_gets_no_stored_blocks_and_no_tiny_picture() {
        // (32x32 with stored blocks)
        let (stored, file) = crate::soft::small_hevc([90, 60]);
        assert!(!for_card(&stored, &file));
        // 64x64 and 32x32 without them.
        let head = [0x42, 1, 1, 1, 0x60, 0, 0, 3, 0, 0x90, 0, 0, 3, 0, 0, 3, 0, 0x1e, 0xa0];
        let with = |rest: &[u8]| {
            let mut t = stored.clone();
            t.params.sps[0] = [&head, rest].concat();
            t
        };
        let good = with(&[0x20, 0x81, 0x05, 0xfd, 0x6f, 0x08, 0x20]);
        assert!(for_card(&good, &file));
        assert!(!for_card(&with(&[0x42, 0x08, 0x5f, 0xd6, 0xf0, 0x82]), &file));
        // The set with stored blocks comes in the stream itself, before the last picture.
        let mut sneaky = good.clone();
        let sps = &stored.params.sps[0];
        let unit = [&(sps.len() as u32).to_be_bytes()[..], sps].concat();
        let last = good.samples[1].offset;
        sneaky.samples[1].size += unit.len();
        assert!(!for_card(&sneaky, &[&file[..last], &unit, &file[last..]].concat()));
        assert!(!for_card(&good, &file[..file.len() - 1]));
    }

    /// Everything else in the unit is as before, so its first bit alone keeps the file from a core.
    #[test]
    fn a_card_gets_no_unit_with_its_first_bit_set() {
        let (mut good, file) = crate::soft::small_hevc([90, 60]);
        // 64x64 without stored blocks, as above, and a set that only the check of the first bit looks at.
        good.params.sps[0].splice(19.., [0x20, 0x81, 0x05, 0xfd, 0x6f, 0x08, 0x20]);
        good.params.vps.push(vec![0x40, 0x01, 0x0c]);
        assert!(for_card(&good, &file));
        for set in 0..3 {
            let mut bad = good.clone();
            [&mut bad.params.vps, &mut bad.params.sps, &mut bad.params.pps][set][0][0] ^= 0x80;
            assert!(!for_card(&bad, &file), "set {set}");
        }
        for s in &good.samples {
            let mut bad = file.clone();
            bad[s.offset + 4] ^= 0x80;
            assert!(!for_card(&good, &bad));
        }
        // Side data before the last picture, whole and damaged, also of a layer that nobody reads.
        let last = good.samples[1].offset;
        for (head, fits) in [([0x4e, 0x01], true), ([0xce, 0x01], false), ([0x4e, 0x09], true), ([0xce, 0x09], false)] {
            let unit = [&[0, 0, 0, 3][..], &head, &[0x80]].concat();
            let mut more = good.clone();
            more.samples[1].size += unit.len();
            assert_eq!(for_card(&more, &[&file[..last], &unit, &file[last..]].concat()), fits, "{head:x?}");
        }
    }

    #[test]
    fn the_end_of_a_sequence_counts_for_the_next_picture() {
        let (t, file) = crate::soft::small_hevc([90, 60]);
        let unit = |s: &crate::mp4::Mp4Sample| [&[0, 0, 1][..], &file[s.offset + 4..s.offset + s.size]].concat();
        let first = [&[0, 0, 1][..], &t.params.sps[0], &[0, 0, 1], &t.params.pps[0], &unit(&t.samples[0])].concat();
        for (mark, restart) in [(&[][..], false), (&[0, 0, 1, 0x48, 0x01], true), (&[0, 0, 0, 1, 0x4a, 0x01], true)] {
            let mut sets = Sets::new();
            // Behind the picture before, as the standard wants it, or in front of the next one.
            assert!(!sets.read(&[&first, mark].concat()).unwrap().unwrap().0.restart);
            assert_eq!(sets.read(&unit(&t.samples[1])).unwrap().unwrap().0.restart, restart);
            assert_eq!(sets.read(&[mark, &unit(&t.samples[1])].concat()).unwrap().unwrap().0.restart, restart);
            assert!(!sets.read(&unit(&t.samples[1])).unwrap().unwrap().0.restart);
        }
    }

    #[test]
    fn tile_sizes_cover_the_picture() {
        assert_eq!(Tiles::One.sizes((20, 12)).unwrap(), (vec![20], vec![12]));
        assert_eq!(Tiles::Even(3, 2).sizes((20, 12)).unwrap(), (vec![6, 7, 7], vec![6, 6]));
        assert_eq!(Tiles::Sizes(vec![2, 8], vec![3]).sizes((20, 12)).unwrap(), (vec![2, 8, 10], vec![3, 9]));
        for bad in [Tiles::Even(21, 1), Tiles::Even(1, 13), Tiles::Sizes(vec![20], vec![3]), Tiles::Sizes(vec![2], vec![12])] {
            assert!(bad.sizes((20, 12)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn blocks_are_counted_tile_by_tile() {
        // Two columns of 2 and 3 blocks, two rows of 1 and 2.
        let order = |t: &Tiles| (0..15).map(|at| t.in_stream((5, 3), at).unwrap()).collect::<Vec<_>>();
        assert_eq!(order(&Tiles::Sizes(vec![2], vec![1])), [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 7, 8, 12, 13, 14]);
        assert_eq!(order(&Tiles::One), (0..15).collect::<Vec<_>>());
        assert!(Tiles::One.in_stream((5, 3), 15).is_err());
    }

    #[test]
    fn scaling_lists_go_out_column_by_column() {
        let t = Scaling::defaults().table();
        assert_eq!(t.len(), SCALING_BYTES);
        assert_eq!(t[..8], [16; 8]);
        assert_eq!(t[16..16 + 96], [16; 96]);
        let mut s = Scaling::defaults();
        // the third scanned factor is right of the first one, the second below it
        s.lists[0][0][1] = 40;
        s.lists[0][0][2] = 50;
        let t = s.table();
        assert_eq!(t[16..16 + 5], [16, 40, 16, 16, 50]);
        let all: Vec<_> = up_right(8).collect();
        assert_eq!(all[..4], [(0, 0), (0, 1), (1, 0), (0, 2)]);
        assert_eq!((all.len(), all[63]), (64, (7, 7)));
    }

    #[test]
    fn reference_sets_can_build_on_each_other() {
        // two earlier pictures at -1 and -3, one later at +2; the last earlier one is not used
        let first = ShortSet::read(&mut bits("011 010 1 1 010 0 010 1"), &[], false).unwrap();
        assert_eq!(first, ShortSet { before: vec![(-1, true), (-3, false)], after: vec![(2, true)] });
        // one picture later: every distance shrinks by one, and the first set's picture joins
        let next = ShortSet::read(&mut bits("1 1 1 1 1 1 1"), &[first], false).unwrap();
        assert_eq!(next, ShortSet { before: vec![(-1, true), (-2, true), (-4, true)], after: vec![(1, true)] });
        // more pictures than the decoder has slots
        let many = "000001010 000001010".to_string() + &"11".repeat(20);
        assert!(ShortSet::read(&mut bits(&many), &[], false).is_err());
    }

    /// `ue`: an Exp-Golomb code as text.
    fn ue(v: u32) -> String {
        let bits = format!("{:b}", v + 1);
        "0".repeat(bits.len() - 1) + &bits
    }

    /// A unit with a start code from its type and the text of its bits, whole with the last bit.
    fn unit(kind: u8, text: &str) -> Vec<u8> {
        let text = text.replace(' ', "") + "1";
        let mut out = vec![0, 0, 1, kind << 1, 1];
        for c in text.as_bytes().chunks(8) {
            let byte = c.iter().enumerate().fold(0, |v, (i, &b)| v | (b - b'0') << (7 - i));
            if byte < 4 && out.len() > 6 && out.ends_with(&[0, 0]) {
                out.push(3);
            }
            out.push(byte);
        }
        out
    }

    /// The parameter sets of a video of 64x64 with blocks of 16x16, whose order has four bits.
    fn parameters(profile: u32, field: bool, blocks: u32) -> Vec<u8> {
        let head = format!("0000 000 1 000 {profile:05b} {:080b} {:08b}", 0, 30);
        let size = [ue(0), ue(1), ue(64), ue(64), "0".into(), ue(0), ue(0), ue(0), "1".into(), ue(4), ue(0), ue(0)].concat();
        let coding = [ue(0), ue(blocks), ue(0), ue(1), ue(0), ue(0), "0000".into(), ue(0), "000".into()].concat();
        let usability = format!("1 0 0 0 0 0 {} 0 0 0 0", u8::from(field));
        let sps = unit(33, &(head + &size + &coding + &usability + "0"));
        let pps = unit(34, &[ue(0), ue(0), "0000000".into(), ue(0), ue(0), ue(0), "000".into(), ue(0), ue(0), "0000 000 00 0".into(), ue(0), "00".into()].concat());
        [sps, pps].concat()
    }

    /// A slice (2: I, 1: P) from block `at` on. `back`: how far its references lie before it.
    fn slice(kind: u8, at: u32, predicts: u32, order: u32, back: &[u32]) -> Vec<u8> {
        let mut t = String::from(if at == 0 { "1" } else { "0" });
        t += if kind >= 16 { "0" } else { "" };
        t += &ue(0);
        t += &if at > 0 { format!("{at:04b}") } else { String::new() };
        t += &ue(predicts);
        if kind != 19 {
            t += &format!("{order:04b} 0 {} {}", ue(back.len() as u32), ue(0));
            let mut last = 0;
            for b in back {
                t += &(ue(b - last - 1) + "1");
                last = *b;
            }
        }
        t += if predicts == 1 { "01" } else { "" };
        t += &ue(0);
        unit(kind, &t)
    }

    /// Takes packets as both decoders do, up to the first block of each picture.
    fn taken(packets: &[Vec<u8>]) -> Result<(), String> {
        let (mut sets, mut dpb) = (Sets::new(), Dpb::new());
        for p in packets {
            let Some((h, units)) = sets.read(p)? else { continue };
            if let Some((turn, _)) = dpb.next(&sets, &h, &units)? {
                dpb.finish((), turn.poc);
            }
        }
        Ok(())
    }

    #[test]
    fn a_picture_whose_reference_is_missing_goes_nowhere() {
        let key = [parameters(1, false, 1), slice(19, 0, 2, 0, &[])].concat();
        let p = |order, back: &[u32]| slice(1, 0, 1, order, back);
        assert_eq!(taken(&[key.clone(), p(1, &[1]), p(2, &[1, 2])]), Ok(()));
        // The picture with order 1 never came: the first, the last or the only one of the list.
        for back in [&[1][..], &[1, 2], &[2, 3]] {
            assert!(taken(&[key.clone(), p(2, back)]).unwrap_err().contains("missing"), "{back:?}");
        }
        // No reference at all, also in a key frame.
        assert!(taken(&[key.clone(), p(1, &[])]).unwrap_err().contains("missing"));
        assert!(taken(&[[parameters(1, false, 1), slice(19, 0, 1, 0, &[])].concat()]).unwrap_err().contains("missing"));
        // A second slice that uses one, behind a first that uses none.
        assert!(taken(&[key, [slice(1, 0, 2, 1, &[]), slice(1, 4, 1, 1, &[])].concat()]).unwrap_err().contains("missing"));
    }

    #[test]
    fn slices_that_contradict_each_other_go_nowhere() {
        let key = [parameters(1, false, 1), slice(19, 0, 2, 0, &[])].concat();
        let two = |second: Vec<u8>| taken(&[key.clone(), slice(1, 0, 1, 1, &[1]), [slice(1, 0, 1, 2, &[1]), second].concat()]);
        assert_eq!(two(slice(1, 4, 1, 2, &[1])), Ok(()));
        // Another order, another set, another kind of unit.
        for bad in [slice(1, 4, 1, 3, &[1]), slice(1, 4, 1, 2, &[1, 2]), slice(1, 4, 1, 2, &[2]), slice(0, 4, 1, 2, &[1])] {
            assert!(two(bad).unwrap_err().contains("do not agree"));
        }
        // Out of order, outside of the picture, and cut inside the header.
        let back = [slice(1, 0, 1, 1, &[1]), slice(1, 5, 1, 1, &[1]), slice(1, 4, 1, 1, &[1])].concat();
        assert!(taken(&[key.clone(), back]).unwrap_err().contains("out of order"));
        assert!(two(slice(1, 4, 1, 2, &[1])[..7].to_vec()).is_err());
    }

    #[test]
    fn fields_other_profiles_and_new_parameters_inside_a_sequence_are_refused() {
        let key = |profile, field, blocks| [parameters(profile, field, blocks), slice(19, 0, 2, 0, &[])].concat();
        assert_eq!(taken(&[key(1, false, 1), key(2, false, 1), key(1, false, 2)]), Ok(()));
        assert!(taken(&[key(1, true, 1)]).unwrap_err().contains("interlaced"));
        // Also when only a later key frame has them.
        assert!(taken(&[key(1, false, 1), key(1, true, 1)]).unwrap_err().contains("interlaced"));
        assert!(taken(&[key(1, false, 1), key(4, false, 1)]).unwrap_err().contains("profile"));
        // Larger blocks from a picture on that is no entry point.
        let p = [parameters(1, false, 2), slice(1, 0, 1, 1, &[1])].concat();
        assert!(taken(&[key(1, false, 1), p]).unwrap_err().contains("inside a sequence"));
        // The processor says the same of a video that it has begun to decode.
        let (t, file) = crate::soft::small_hevc([90, 60]);
        let picture = |i: usize, profile: u8| {
            let mut sps = t.params.sps[0].clone();
            sps[3] = profile;
            let s = &t.samples[i];
            [&[0, 0, 1], &sps[..], &[0, 0, 1], &t.params.pps[0], &[0, 0, 1], &file[s.offset + 4..s.offset + s.size]].concat()
        };
        let mut dec = crate::soft::Decoder::new(crate::MediaCodec::Hevc, (64, 64)).unwrap();
        assert!(dec.picture(&picture(0, 1), true).unwrap().is_some());
        assert!(dec.picture(&picture(1, 4), true).err().unwrap().contains("profile"));
        assert!(dec.picture(&picture(1, 1), true).unwrap().is_some());
    }

    #[test]
    fn a_header_that_ends_early_is_an_error() {
        assert!(ShortSet::read(&mut bits("011 010 1 1"), &[], false).is_err());
        assert!(Pps::read(&mut bits("1 1 0 0 000 0")).is_err());
        assert!(Sps::read(&mut Bits::new(&[1, 1, 0x60, 0, 0], 64)).is_err());
    }
}
