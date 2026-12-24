//! HEVC on a decoder core. The core parses the slices; this side reads the parameter sets and the
//! start of the first slice header, works out picture order and the reference picture set (ITU-T
//! H.265, clause 8.3), and gives the core the reference frames and their order.

use std::sync::Arc;

use super::bits::{units, Bits};
use super::mem::Span;
use super::picture::{Frame, Frames, Shape, Window, MAX_SIDE};
use super::regs::{self, base, hevc as f, Field, Regs};
use super::{Coded, Host, Look};
use crate::media::Colour;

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
struct Scaling {
    lists: [[[u8; 64]; 6]; 4],
    dc: [[u8; 6]; 4],
}

impl Scaling {
    fn defaults() -> Self {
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
fn up_right(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..2 * n - 1).flat_map(move |d| (0..=d).map(move |x| (x, d - x)).filter(move |&(x, y)| x < n && y < n))
}

/// A short-term reference picture set: order distance and whether the current picture uses it,
/// nearest first, earlier pictures then later ones.
#[derive(Clone, Debug, Default, PartialEq)]
struct ShortSet {
    before: Vec<(i32, bool)>,
    after: Vec<(i32, bool)>,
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

#[derive(Clone, Debug, PartialEq)]
struct Sps {
    width: u32,
    height: u32,
    window: Window,
    depth: u32,
    poc_len: u32,
    reorder: usize,
    min_cb: u32,
    ctb: u32,
    min_tb: u32,
    max_tb: u32,
    inter_depth: u32,
    intra_depth: u32,
    scaling: Option<Scaling>,
    amp: bool,
    sao: bool,
    sets: Vec<ShortSet>,
    /// Order bits and use of the long-term pictures a slice can name by number.
    long: Option<Vec<(u32, bool)>>,
    temporal_mvp: bool,
    strong_intra: bool,
    colour: Colour,
    /// The stream has no temporal layers.
    one_layer: bool,
}

impl Sps {
    fn read(b: &mut Bits) -> Result<(usize, Self), String> {
        b.skip(4)?;
        let sub_layers = b.u(3)?;
        b.skip(1 + 88 + 8)?;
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
        let depth = 8 + b.ue_max(8, "bit depth")?;
        if 8 + b.ue_max(8, "bit depth")? != depth || depth > 10 {
            return Err("HEVC with more than 10 bits, or with unequal depths".into());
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
        if !(4..=6).contains(&ctb) || max_tb > 5 || width % (1 << min_cb) != 0 || height % (1 << min_cb) != 0 {
            return Err("HEVC block sizes do not fit the picture".into());
        }
        let mut scaling = None;
        if b.flag()? {
            scaling = Some(if b.flag()? { Scaling::read(b)? } else { Scaling::defaults() });
        }
        let amp = b.flag()?;
        let sao = b.flag()?;
        if b.flag()? {
            return Err("HEVC with PCM blocks".into());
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
            sets,
            long,
            temporal_mvp: b.flag()?,
            strong_intra: b.flag()?,
            colour: Colour::VIDEO,
            one_layer: sub_layers == 0,
        };
        // A damaged usability block costs only the colours.
        if b.flag().unwrap_or(false) {
            s.colour = b.video_signal().unwrap_or(s.colour);
        }
        Ok((id, s))
    }

    fn shape(&self) -> Shape {
        let motion = self.width.div_ceil(64) as usize * self.height.div_ceil(64) as usize * 256;
        Shape { width: self.width.next_multiple_of(8), height: self.height.next_multiple_of(8), depth: self.depth, motion }
    }

    fn ctbs(&self) -> (u32, u32) {
        (self.width.div_ceil(1 << self.ctb), self.height.div_ceil(1 << self.ctb))
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tiles {
    One,
    Even(u32, u32),
    Sizes(Vec<u32>, Vec<u32>),
}

impl Tiles {
    /// Column widths and row heights in coding tree blocks (clause 6.5.1).
    // TODO(rusty-bends-overhaul): the sizes are positive and add up to the picture.
    fn sizes(&self, (w, h): (u32, u32)) -> Result<(Vec<u32>, Vec<u32>), String> {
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
struct Pps {
    sps: usize,
    dependent: bool,
    output_flag: bool,
    extra_bits: u32,
    sign_hiding: bool,
    cabac_init: bool,
    refs: [u32; 2],
    init_qp: i32,
    const_intra: bool,
    transform_skip: bool,
    cu_qp_delta: Option<u32>,
    chroma_qp: [i32; 2],
    slice_chroma_qp: bool,
    weight_pred: bool,
    weight_bipred: bool,
    bypass: bool,
    tiles: Tiles,
    entropy_sync: bool,
    filter_tile_edges: bool,
    filter_slice_edges: bool,
    filter_control: bool,
    filter_override: bool,
    filter_off: bool,
    beta_tc: [i32; 2],
    scaling: Option<Scaling>,
    list_change: bool,
    parallel_merge: u32,
    header_extension: bool,
}

impl Pps {
    fn read(b: &mut Bits) -> Result<(usize, Self), String> {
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

#[derive(Clone, Debug)]
struct Slice {
    pps: usize,
    kind: u8,
    temporal_id: u8,
    shown: bool,
    poc_lsb: i32,
    set: ShortSet,
    /// Order (whole, or only its low bits) and use of the long-term references.
    long: Vec<(i32, bool, bool)>,
    /// Bits from the output flag to the end of the reference set; the core reads around them.
    skip: u32,
}

impl Slice {
    fn idr(&self) -> bool {
        matches!(self.kind, 19 | 20)
    }

    fn random_access(&self) -> bool {
        (16..=23).contains(&self.kind)
    }

    /// Reads the first slice of a picture; `None` when the unit continues one.
    fn read(unit: &[u8], sps: &[Option<Sps>], pps: &[Option<Pps>]) -> Result<Option<Self>, String> {
        let kind = unit[0] >> 1 & 63;
        let b = &mut Bits::new(unit.get(2..).ok_or("empty slice")?, HEADER);
        if !b.flag()? {
            return Ok(None);
        }
        if (16..=23).contains(&kind) {
            b.skip(1)?;
        }
        let id = b.ue_max(63, "PPS number")? as usize;
        let p = pps[id].as_ref().ok_or("slice names a missing PPS")?;
        let s = sps[p.sps].as_ref().ok_or("slice names a missing SPS")?;
        b.skip(p.extra_bits)?;
        b.ue_max(2, "slice type")?;
        let at = b.pos();
        let shown = !p.output_flag || b.flag()?;
        let mut h = Self {
            pps: id,
            kind,
            temporal_id: (unit[1] & 7).saturating_sub(1),
            shown,
            poc_lsb: 0,
            set: ShortSet::default(),
            long: Vec::new(),
            skip: (b.pos() - at) as u32,
        };
        if h.idr() {
            return Ok(Some(h));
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
        Ok(Some(h))
    }
}

#[derive(Clone)]
struct Ref {
    frame: Arc<Frame>,
    poc: i32,
    long: bool,
}

/// State of one HEVC stream.
pub(super) struct Stream {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    frames: Option<Frames>,
    slots: [Option<Ref>; SLOTS],
    prev_poc: i32,
    /// Pictures that lean on what came before the last entry point are left out.
    skip_leading: bool,
    started: bool,
}

impl Stream {
    pub fn new() -> Self {
        Self {
            sps: vec![None; 16],
            pps: vec![None; 64],
            frames: None,
            slots: std::array::from_fn(|_| None),
            prev_poc: 0,
            skip_leading: false,
            started: false,
        }
    }

    /// Decodes one access unit.
    pub fn decode(&mut self, host: &mut Host, packet: &[u8]) -> Result<Option<Coded>, String> {
        let mut slices: Vec<&[u8]> = Vec::new();
        let mut first: Option<Slice> = None;
        for u in units(packet).into_iter().filter(|u| u.len() > 2 && u[0] & 1 == 0 && u[1] >> 3 == 0) {
            match u[0] >> 1 & 63 {
                33 => {
                    let (id, s) = Sps::read(&mut Bits::new(&u[2..], usize::MAX))?;
                    self.sps[id] = Some(s);
                }
                34 => {
                    let (id, p) = Pps::read(&mut Bits::new(&u[2..], usize::MAX))?;
                    self.pps[id] = Some(p);
                }
                36 | 37 => self.started = false,
                0..=9 | 16..=21 => {
                    if let Some(h) = Slice::read(u, &self.sps, &self.pps)? {
                        if first.is_some() {
                            return Err("two pictures in one packet".into());
                        }
                        first = Some(h);
                    } else if first.is_none() {
                        return Err("a picture without its first slice".into());
                    }
                    slices.push(u);
                }
                _ => {}
            }
        }
        let Some(h) = first else { return Ok(None) };
        let pps = self.pps[h.pps].clone().ok_or("missing PPS")?;
        let sps = self.sps[pps.sps].clone().ok_or("missing SPS")?;
        // An entry point: nothing before it is referred to.
        let entry = h.random_access() && (!self.started || h.kind != 21);
        if entry {
            self.slots = std::array::from_fn(|_| None);
            self.skip_leading = true;
            self.started = true;
        } else if h.random_access() {
            self.skip_leading = false;
        }
        if !self.started {
            return Err("the stream does not start with a key frame".into());
        }
        if self.skip_leading && matches!(h.kind, 8 | 9) {
            return Ok(None);
        }
        let poc = self.order(&sps, &h, entry);
        let shape = sps.shape();
        if self.frames.as_ref().is_none_or(|f| *f.shape() != shape) {
            if !entry {
                return Err("the picture size changes inside a sequence".into());
            }
            host.check_size(&shape, "HEVC", SMALL)?;
            self.frames = Some(Frames::new(shape));
        }
        let lists = self.references(&sps, &h, poc);
        let out = self.frames.as_mut().unwrap().take(host.mem())?;
        // Pictures of the lowest layer that the stream marks as unused by others.
        if !host.wanted && sps.one_layer && h.kind < 16 && h.kind % 2 == 0 {
            return Ok(None);
        }
        let stream = host.stream(slices.iter().copied())?;
        let mut r = self.regs(&sps, &pps, &h, poc, &out, stream, &lists)?;
        self.tables(host, &sps, &pps, &mut r)?;
        let pack = out.packer(shape.height, false, [9, 10])?;
        let look = Look { win: sps.window, depth: sps.depth, grey: false, colour: sps.colour };
        let frame = host.run(&mut r, look, Some(&pack))?;
        if let Some(s) = self.slots.iter_mut().find(|s| s.is_none()) {
            *s = Some(Ref { frame: out, poc, long: false });
        }
        Ok(Some(Coded { frame: frame.filter(|_| h.shown), order: poc, first: entry, restart_after: false, reorder: sps.reorder }))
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

    /// Applies the reference picture set (clause 8.3.2): drops what it does not name, and returns
    /// the slots of the pictures that this one uses, for list 0 and list 1.
    fn references(&mut self, s: &Sps, h: &Slice, poc: i32) -> [Vec<usize>; 2] {
        let mask = (1i32 << s.poc_len) - 1;
        let find = |slots: &[Option<Ref>; SLOTS], want: i32, low: bool| {
            slots.iter().position(|r| r.as_ref().is_some_and(|r| if low { r.poc & mask == want } else { r.poc == want }))
        };
        let mut keep = [false; SLOTS];
        let [mut before, mut after, mut long]: [Vec<usize>; 3] = Default::default();
        for (value, whole, used) in &h.long {
            let want = if *whole { (poc & !mask).wrapping_add(*value) } else { *value };
            if let Some(i) = find(&self.slots, want, !whole) {
                keep[i] = true;
                if let Some(r) = &mut self.slots[i] {
                    r.long = true;
                }
                if *used {
                    long.push(i);
                }
            }
        }
        for (set, list) in [(&h.set.before, &mut before), (&h.set.after, &mut after)] {
            for (d, used) in set {
                if let Some(i) = find(&self.slots, poc.wrapping_add(*d), false).filter(|&i| !keep[i]) {
                    keep[i] = true;
                    if *used {
                        list.push(i);
                    }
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
        r.set(regs::DEPTH_Y, s.depth - 8);
        r.set(regs::DEPTH_C, s.depth - 8);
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
        let spare = self.slots.iter().flatten().next().map_or(out, |d| &*d.frame);
        let mut long = 0u32;
        for (i, slot) in self.slots.iter().enumerate() {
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
    fn tile_sizes_cover_the_picture() {
        assert_eq!(Tiles::One.sizes((20, 12)).unwrap(), (vec![20], vec![12]));
        assert_eq!(Tiles::Even(3, 2).sizes((20, 12)).unwrap(), (vec![6, 7, 7], vec![6, 6]));
        assert_eq!(Tiles::Sizes(vec![2, 8], vec![3]).sizes((20, 12)).unwrap(), (vec![2, 8, 10], vec![3, 9]));
        for bad in [Tiles::Even(21, 1), Tiles::Even(1, 13), Tiles::Sizes(vec![20], vec![3]), Tiles::Sizes(vec![2], vec![12])] {
            assert!(bad.sizes((20, 12)).is_err(), "{bad:?}");
        }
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

    #[test]
    fn a_header_that_ends_early_is_an_error() {
        assert!(ShortSet::read(&mut bits("011 010 1 1"), &[], false).is_err());
        assert!(Pps::read(&mut bits("1 1 0 0 000 0")).is_err());
        assert!(Sps::read(&mut Bits::new(&[1, 1, 0x60, 0, 0], 64)).is_err());
    }
}
