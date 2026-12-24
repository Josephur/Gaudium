//! HEVC on the processor (ITU-T H.265, clause 8): Main and Main 10, in 4:2:0.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::hevc_cabac::{contexts, Cabac, Contexts, Offsets, Rules as Coding, Split};
use super::hevc_filter::{Drawn, Rules as Filter, Unit};
use super::hevc_header::{self as header, Header, Weights};
use super::hevc_intra as intra;
use super::hevc_motion as motion;
use super::hevc_residual::{self as residual, chroma_qp, Block, Factors, How, Levels, Room};
use super::hevc_vectors::{Collocated, Field, Lists, Motion, Old, Spot};
use super::{Plane, Sample, Shown};
use crate::media::native::bits::payload;
use crate::media::native::hevc::{Dpb, Named, Pps, Sets, Slice, Sps, Tiles, Turn};
use crate::media::native::Coded;

/// Longest time for one picture.
const LIMIT: Duration = Duration::from_secs(20);

/// A finished picture.
pub(in crate::media) struct Picture<S> {
    /// Luma, Cb and Cr, rows without a gap.
    planes: [Vec<S>; 3],
    width: usize,
    order: i32,
    motion: Vec<Old>,
}

impl<S: Sample> Picture<S> {
    fn plane(&self, i: usize) -> Plane<'_, S> {
        let width = self.width >> usize::from(i > 0);
        Plane { data: &self.planes[i], stride: width, width, height: self.planes[i].len() / width }
    }
}

/// The coding tree blocks of a picture and the order they come in (clause 6.5.1).
struct Grid {
    width: usize,
    /// By place in the stream: the number in rows over the picture, and the way back.
    to_raster: Vec<u32>,
    to_stream: Vec<u32>,
    tile: Vec<u16>,
    /// First column of the tile that a column is in.
    left: Vec<usize>,
}

impl Grid {
    // TODO(rusty-bends-overhaul): every block of the picture comes exactly once.
    fn new(s: &Sps, tiles: &Tiles) -> Result<Self, String> {
        let (w, h) = s.ctbs();
        let (columns, rows) = tiles.sizes((w, h))?;
        let (width, all) = (w as usize, (w * h) as usize);
        let mut g = Self { width, to_raster: Vec::with_capacity(all), to_stream: vec![0; all], tile: vec![0; all], left: vec![0; width] };
        let (mut top, mut number) = (0, 0);
        for h in rows {
            let mut left = 0;
            for &w in &columns {
                g.left[left as usize..(left + w) as usize].fill(left as usize);
                for at in (top..top + h).flat_map(|y| (left..left + w).map(move |x| y as usize * width + x as usize)) {
                    g.to_stream[at] = g.to_raster.len() as u32;
                    g.to_raster.push(at as u32);
                    g.tile[at] = number;
                }
                left += w;
                number += 1;
            }
            top += h;
        }
        Ok(g)
    }
}

/// Order of the 4x4 blocks inside a coding tree block, by row and column.
const ORDER: [[u8; 16]; 16] = {
    let mut t = [[0; 16]; 16];
    let mut i = 0;
    while i < 256 {
        let (x, y) = (i & 1 | i >> 1 & 2 | i >> 2 & 4 | i >> 3 & 8, i >> 1 & 1 | i >> 2 & 2 | i >> 3 & 4 | i >> 4 & 8);
        t[y][x] = i as u8;
        i += 1;
    }
    t
};

/// What all blocks of a slice need.
struct Context<'a, S> {
    head: &'a Header,
    number: u16,
    refs: [Vec<Option<&'a Picture<S>>>; 2],
    field: Field<'a>,
    factors: &'a Factors,
}

/// Coding tree blocks next to the current one that belong to the same slice and tile.
#[derive(Clone, Copy, Default)]
struct Around {
    left: bool,
    above: bool,
    corner: bool,
    right: bool,
    /// Whether edges are smoothed on the left side and on top.
    smooth: [bool; 2],
}

/// A coding block.
#[derive(Clone, Copy)]
struct Coding8 {
    x: usize,
    y: usize,
    log: u32,
    intra: bool,
    bypass: bool,
    split: Split,
    /// Modes of the luma blocks and of chroma.
    modes: [u8; 4],
    chroma: u8,
    depth: u32,
}

/// A picture while it is drawn.
struct Canvas<'a, S> {
    s: &'a Sps,
    p: &'a Pps,
    grid: &'a Grid,
    planes: [Vec<S>; 3],
    width: usize,
    height: usize,
    /// By 8x8 samples.
    units: Vec<Unit>,
    /// By 4x4 samples: intra modes, motion, whether luma has a residual, and strengths of the edges on
    /// the left and on top.
    modes: Vec<u8>,
    motion: Vec<Motion>,
    coded: Vec<bool>,
    edges: [Vec<u8>; 2],
    /// By coding tree block.
    slice: Vec<u16>,
    offsets: Vec<[Offsets; 3]>,
    slices: Vec<Filter>,
    // The current coding tree block.
    ctb: [usize; 2],
    around: Around,
    /// Quantisation: of the last coding block, the prediction for the group, the difference, whether
    /// that was sent, and what the current block has.
    last_qp: i32,
    group_qp: i32,
    delta: Option<i32>,
    qp: i32,
    levels: Box<Levels>,
    room: Box<Room>,
    /// Predictions before they are weighted.
    pieces: Box<[[i16; 64 * 64]; 2]>,
}

type Done = Result<(), &'static str>;

impl<'a, S: Sample> Canvas<'a, S> {
    fn new(s: &'a Sps, p: &'a Pps, grid: &'a Grid) -> Self {
        let (width, height) = (s.width as usize, s.height as usize);
        let all = width * height;
        let ctbs = grid.to_raster.len();
        Self {
            s,
            p,
            grid,
            planes: [all, all / 4, all / 4].map(|n| vec![S::default(); n]),
            width,
            height,
            units: vec![Unit::default(); all / 64],
            modes: vec![intra::DC; all / 16],
            motion: vec![Motion::NONE; all / 16],
            coded: vec![false; all / 16],
            edges: [vec![0; all / 16], vec![0; all / 16]],
            slice: vec![0; ctbs],
            offsets: vec![[Offsets::None; 3]; ctbs],
            slices: Vec::new(),
            ctb: [0; 2],
            around: Around::default(),
            last_qp: 0,
            group_qp: 0,
            delta: None,
            qp: 0,
            levels: Box::new(Levels::new()),
            room: Box::new(Room::new()),
            pieces: Box::new([[0; 64 * 64]; 2]),
        }
    }

    /// Place of a luma sample among the blocks of 4x4, and of 8x8.
    fn small(&self, x: usize, y: usize) -> usize {
        y / 4 * (self.width / 4) + x / 4
    }

    fn unit(&self, x: usize, y: usize) -> usize {
        y / 8 * (self.width / 8) + x / 8
    }

    /// Whether the luma sample at `to`, near the block at `from` in the current coding tree block, was
    /// drawn before it and may be used (clause 6.4.1).
    // TODO(rusty-bends-overhaul): what this allows is inside the picture and already drawn.
    fn there(&self, from: [usize; 2], to: [i32; 2]) -> bool {
        let [Ok(x), Ok(y)] = to.map(usize::try_from) else { return false };
        if x >= self.width || y >= self.height {
            return false;
        }
        let size = 1 << self.s.ctb;
        let [left, top] = self.ctb;
        let row = if y < top { 0 } else if y < top + size { 1 } else { return false };
        let column = if x < left { 0 } else if x < left + size { 1 } else { 2 };
        match (row, column) {
            (0, 0) => self.around.corner,
            (0, 1) => self.around.above,
            (0, _) => self.around.right,
            (_, 0) => self.around.left,
            (_, 1) => {
                let order = |x: usize, y: usize| ORDER[(y - top) / 4][(x - left) / 4];
                order(x, y) <= order(from[0], from[1])
            }
            _ => false,
        }
    }

    /// Reads and draws one segment of a slice, which starts at place `at` of the stream. Returns the place
    /// after it.
    fn segment(&mut self, c: &Context<S>, data: &[u8], mut at: usize, fresh: bool, kept: &mut [Contexts; 2], until: Instant) -> Result<usize, String> {
        let grid = self.grid;
        let start = contexts(c.head.contexts, c.head.qp);
        if fresh {
            self.last_qp = c.head.qp;
        }
        let mut cabac = Cabac::new(data, if fresh { start } else { kept[1] });
        let begin = at;
        loop {
            if Instant::now() > until {
                return Err("the picture takes too long".into());
            }
            let me = grid.to_raster[at] as usize;
            let (x, y) = (me % grid.width, me / grid.width);
            self.enter(c, me);
            let new_tile = at == 0 || grid.tile[me] != grid.tile[grid.to_raster[at - 1] as usize];
            let new_row = self.p.entropy_sync && x == grid.left[x];
            if new_tile || new_row {
                let from = if !new_tile && self.around.right { kept[0] } else { start };
                self.last_qp = c.head.qp;
                if at == begin {
                    cabac = Cabac::new(data, from);
                } else {
                    if !cabac.end() {
                        return Err("damaged HEVC: a part of a slice does not end".into());
                    }
                    cabac.restart(from);
                }
            }
            if c.head.sao != [false; 2] {
                self.read_offsets(c, &mut cabac, me);
            }
            self.tree(c, &mut cabac, x << self.s.ctb, y << self.s.ctb, self.s.ctb, 0).map_err(|e| format!("damaged HEVC: {e}"))?;
            if !cabac.inside() {
                return Err("damaged HEVC: a slice ends early".into());
            }
            if self.p.entropy_sync && x == grid.left[x] + 1 {
                kept[0] = cabac.contexts();
            }
            at += 1;
            if cabac.end() {
                kept[1] = cabac.contexts();
                return Ok(at);
            }
            if at == grid.to_raster.len() {
                return Err("damaged HEVC: a slice goes on after the last block".into());
            }
        }
    }

    /// Makes `me` the current coding tree block.
    fn enter(&mut self, c: &Context<S>, me: usize) {
        let grid = self.grid;
        let (x, y) = (me % grid.width, me / grid.width);
        self.ctb = [x << self.s.ctb, y << self.s.ctb];
        self.slice[me] = c.number;
        // The slices of a picture come one after the other, so a block of this one is not before its first.
        let first = grid.to_stream[c.head.filter.first as usize];
        let mine = |there: bool, back: usize| {
            there && grid.to_stream[me - back] >= first && grid.to_stream[me - back] < grid.to_stream[me] && grid.tile[me - back] == grid.tile[me]
        };
        let filter = &c.head.filter;
        let smooth = |there: bool, back: usize| {
            there
                && !filter.off
                && (filter.across || grid.to_stream[me - back] >= first)
                && (self.p.filter_tile_edges || grid.tile[me - back] == grid.tile[me])
        };
        let w = grid.width;
        self.around = Around {
            left: mine(x > 0, 1),
            above: mine(y > 0, w),
            corner: mine(x > 0 && y > 0, w + 1),
            right: mine(x + 1 < w && y > 0, w.wrapping_sub(1)),
            smooth: [smooth(x > 0, 1), smooth(y > 0, w)],
        };
    }

    fn read_offsets(&mut self, c: &Context<S>, cabac: &mut Cabac, me: usize) {
        self.offsets[me] = if self.around.left && cabac.sao_merge() {
            self.offsets[me - 1]
        } else if self.around.above && cabac.sao_merge() {
            self.offsets[me - self.grid.width]
        } else {
            let [y] = if c.head.sao[0] { cabac.sao::<1>(self.s.depth[0]) } else { [Offsets::None] };
            let [b, r] = if c.head.sao[1] { cabac.sao::<2>(self.s.depth[1]) } else { [Offsets::None; 2] };
            [y, b, r]
        };
    }

    /// Clause 7.3.8.4.
    fn tree(&mut self, c: &Context<S>, cabac: &mut Cabac, x: usize, y: usize, log: u32, depth: u8) -> Done {
        let n = 1usize << log;
        let split = if x + n <= self.width && y + n <= self.height && log > self.s.min_cb {
            let deeper = self.beside(x, y).filter(|u| u.depth > depth).count();
            cabac.split(deeper)
        } else {
            log > self.s.min_cb
        };
        if self.p.cu_qp_delta.is_some_and(|d| log + d >= self.s.ctb) {
            self.delta = None;
            self.group_qp = self.predicted_qp(x, y);
        }
        if !split {
            return self.coding_block(c, cabac, x, y, log, depth);
        }
        let h = n / 2;
        for (x, y) in [(x, y), (x + h, y), (x, y + h), (x + h, y + h)] {
            if x < self.width && y < self.height {
                self.tree(c, cabac, x, y, log - 1, depth + 1)?;
            }
        }
        Ok(())
    }

    /// The blocks to the left and above that are there.
    fn beside(&self, x: usize, y: usize) -> impl Iterator<Item = &Unit> {
        let [left, top] = self.ctb;
        let a = (x > left || self.around.left).then(|| &self.units[self.unit(x - 1, y)]);
        let b = (y > top || self.around.above).then(|| &self.units[self.unit(x, y - 1)]);
        a.into_iter().chain(b)
    }

    /// The prediction for a quantisation group (clause 8.6.1).
    fn predicted_qp(&self, x: usize, y: usize) -> i32 {
        let [left, top] = self.ctb;
        let a = if x > left { i32::from(self.units[self.unit(x - 1, y)].qp) } else { self.last_qp };
        let b = if y > top { i32::from(self.units[self.unit(x, y - 1)].qp) } else { self.last_qp };
        (a + b + 1) >> 1
    }

    fn set_qp(&mut self) {
        let more = 6 * (self.s.depth[0] as i32 - 8);
        self.qp = if self.p.cu_qp_delta.is_some() {
            (self.group_qp + self.delta.unwrap_or(0) + 52 + 2 * more).rem_euclid(52 + more) - more
        } else {
            self.last_qp
        };
    }

    /// Clause 7.3.8.5.
    fn coding_block(&mut self, c: &Context<S>, cabac: &mut Cabac, x: usize, y: usize, log: u32, depth: u8) -> Done {
        let n = 1usize << log;
        let inter = c.head.start.predicts != 2;
        let bypass = self.p.bypass && cabac.bypass_block();
        let skipped = inter && {
            let near = self.beside(x, y).filter(|u| u.skipped).count();
            cabac.skipped(near)
        };
        let intra = !skipped && (!inter || cabac.intra());
        let smallest = log == self.s.min_cb;
        let split = if skipped || intra && !smallest {
            Split::Whole
        } else if intra {
            if cabac.undivided() { Split::Whole } else { Split::Quarters }
        } else {
            cabac.parts(smallest, log, self.s.amp)
        };
        if intra && split == Split::Quarters && log == self.s.min_tb {
            return Err("a block is split too far");
        }
        self.set_qp();
        let mut unit = Unit { qp: self.qp as i8, depth, intra, skipped, kept: bypass };
        let mut cu = Coding8 { x, y, log, intra, bypass, split, modes: [intra::DC; 4], chroma: intra::DC, depth: 0 };
        let raw = self.s.raw.filter(|r| intra && split == Split::Whole && (r.sizes[0]..=r.sizes[1]).contains(&log) && cabac.raw());
        unit.kept |= raw.is_some_and(|r| r.unfiltered);
        self.fill_units(x, y, n, unit);
        let mut merged = skipped;
        if let Some(r) = raw {
            self.raw_block(cabac, x, y, n, r.depth);
        } else if intra {
            self.read_modes(cabac, &mut cu);
        } else {
            merged = self.predictions(c, cabac, &cu, skipped, depth)?;
        }
        let residual = !skipped && raw.is_none() && (intra || merged && split == Split::Whole || cabac.any_residual());
        if residual {
            cu.depth = if intra { self.s.intra_depth + u32::from(split != Split::Whole) } else { self.s.inter_depth };
            self.transform(c, cabac, &cu, [x, y], [x, y], log, 0, 0, [true; 2])?;
        } else {
            self.outline(x, y, n, false);
        }
        if !intra {
            self.outline_parts(&cu);
        }
        if self.qp != i32::from(unit.qp) {
            unit.qp = self.qp as i8;
            self.fill_units(x, y, n, unit);
        }
        self.last_qp = self.qp;
        Ok(())
    }

    fn fill_units(&mut self, x: usize, y: usize, n: usize, u: Unit) {
        let row = self.width / 8;
        let at = self.unit(x, y);
        for line in self.units[at..].chunks_mut(row).take(n / 8) {
            line[..n / 8].fill(u);
        }
    }

    fn raw_block(&mut self, cabac: &mut Cabac, x: usize, y: usize, n: usize, depth: [u32; 2]) {
        let (w, planes) = (self.width, &mut self.planes);
        let [up, up_chroma] = [0, 1].map(|i| self.s.depth[i] - depth[i]);
        let chroma = (y / 2 * (w / 2) + x / 2, w / 2, n / 2);
        let blocks = [(y * w + x, w, n), chroma, chroma];
        let (mut plane, mut i) = (0, 0);
        cabac.raw_samples(&[(n * n, depth[0]), (n * n / 2, depth[1])], |v| {
            let (at, stride, n) = blocks[plane];
            planes[plane][at + i / n * stride + i % n] = S::put(i32::from(v) << if plane == 0 { up } else { up_chroma });
            i += 1;
            if i == n * n {
                (plane, i) = (plane + 1, 0);
            }
        });
    }

    /// The modes of an intra block.
    fn read_modes(&mut self, cabac: &mut Cabac, cu: &mut Coding8) {
        let parts = if cu.split == Split::Whole { 1 } else { 4 };
        let side = (1usize << cu.log) / if parts == 4 { 2 } else { 1 };
        let mut likely = [false; 4];
        likely[..parts].fill_with(|| cabac.likely_mode());
        let row = self.width / 4;
        for i in 0..parts {
            let (x, y) = (cu.x + i % 2 * side, cu.y + i / 2 * side);
            let (index, rest) = if likely[i] { (Some(cabac.likely_index()), 0) } else { (None, cabac.other_mode()) };
            let at = self.small(x, y);
            let [left, top] = self.ctb;
            // (blocks that are not intra have the mode for "none")
            let a = if x > left || self.around.left { self.modes[at - 1] } else { intra::DC };
            let b = if y > top { self.modes[at - row] } else { intra::DC };
            let mode = intra::mode([a, b], index, rest);
            cu.modes[i] = mode;
            for line in self.modes[at..].chunks_mut(row).take(side / 4) {
                line[..side / 4].fill(mode);
            }
        }
        if parts == 1 {
            cu.modes = [cu.modes[0]; 4];
        }
        cu.chroma = intra::chroma_mode(cabac.chroma_mode(), cu.modes[0]);
    }

    /// The prediction blocks of an inter block. Returns whether the first one is merged.
    fn predictions(&mut self, c: &Context<S>, cabac: &mut Cabac, cu: &Coding8, skipped: bool, depth: u8) -> Result<bool, &'static str> {
        let n = 1usize << cu.log;
        let (h, q) = (n / 2, n / 4);
        let parts: &[[usize; 4]] = &match cu.split {
            Split::Whole => [[0, 0, n, n], [0; 4], [0; 4], [0; 4]],
            Split::Halves { across: true } => [[0, 0, n, h], [0, h, n, h], [0; 4], [0; 4]],
            Split::Halves { across: false } => [[0, 0, h, n], [h, 0, h, n], [0; 4], [0; 4]],
            Split::Quarters => [[0, 0, h, h], [h, 0, h, h], [0, h, h, h], [h, h, h, h]],
            Split::Uneven { across: true, small_first: true } => [[0, 0, n, q], [0, q, n, n - q], [0; 4], [0; 4]],
            Split::Uneven { across: true, small_first: false } => [[0, 0, n, n - q], [0, n - q, n, q], [0; 4], [0; 4]],
            Split::Uneven { across: false, small_first: true } => [[0, 0, q, n], [q, 0, n - q, n], [0; 4], [0; 4]],
            Split::Uneven { across: false, small_first: false } => [[0, 0, n - q, n], [n - q, 0, q, n], [0; 4], [0; 4]],
        };
        let mut first = false;
        for (i, &[x, y, w, h]) in parts.iter().enumerate().filter(|p| p.1[2] > 0) {
            let int = |v: usize| v as i32;
            let s = Spot {
                cb: [int(cu.x), int(cu.y)],
                cb_size: int(n),
                at: [int(cu.x + x), int(cu.y + y)],
                size: [int(w), int(h)],
                number: i,
                split: cu.split,
            };
            let merged = skipped || cabac.merged();
            if i == 0 {
                first = merged;
            }
            let m = if merged {
                let index = cabac.merge_index(c.head.candidates as u32);
                c.field.merge(&s, index, |s, at| self.motion_at(s, at))
            } else {
                self.own_motion(c, cabac, &s, depth)?
            };
            let (x, y) = (cu.x + x, cu.y + y);
            let (at, row) = (self.small(x, y), self.width / 4);
            for line in self.motion[at..].chunks_mut(row).take(h / 4) {
                line[..w / 4].fill(m);
            }
            self.compensate(c, &m, [x, y], [w, h])?;
        }
        Ok(first)
    }

    /// The motion at a place outside of a prediction block (clause 6.4.2).
    fn motion_at(&self, s: &Spot, at: [i32; 2]) -> Option<Motion> {
        let inside = (0..2).all(|i| at[i] >= s.cb[i] && at[i] < s.cb[i] + s.cb_size);
        let ok = if inside {
            // The third of four blocks is not there yet for the second one.
            !(s.size.map(|v| 2 * v) == [s.cb_size; 2] && s.number == 1 && at[1] >= s.cb[1] + s.size[1] && at[0] < s.cb[0] + s.size[0])
        } else {
            self.there(s.at.map(|v| v as usize), at)
        };
        ok.then(|| self.motion[self.small(at[0] as usize, at[1] as usize)]).filter(Motion::used)
    }

    /// Clause 7.3.8.6, for blocks that are not merged.
    fn own_motion(&mut self, c: &Context<S>, cabac: &mut Cabac, s: &Spot, depth: u8) -> Result<Motion, &'static str> {
        let count = c.field.lists.count;
        let use_list = if c.field.two_lists { cabac.direction(s.size[0] + s.size[1] == 12, usize::from(depth)) } else { [true, false] };
        let mut sent = [None; 2];
        for l in (0..2).filter(|&l| use_list[l]) {
            let r = cabac.reference(count[l]);
            let d = if l == 1 && c.head.one_difference && use_list[0] { [0; 2] } else { cabac.difference()? };
            sent[l] = Some((r, d, cabac.predictor()));
        }
        let mut of = [None; 2];
        for (l, v) in sent.into_iter().enumerate() {
            if let Some((r, d, which)) = v {
                let p = c.field.predict(s, l, r, which, |s, at| self.motion_at(s, at));
                of[l] = Some((r, [0, 1].map(|i| p[i].wrapping_add(d[i] as i16))));
            }
        }
        Ok(c.field.own(of))
    }

    /// Draws the prediction of a block (clause 8.5.3.3).
    fn compensate(&mut self, c: &Context<S>, m: &Motion, [x, y]: [usize; 2], [w, h]: [usize; 2]) -> Done {
        let refs = m.refs.map(|r| usize::try_from(r).ok());
        for (plane, to) in self.planes.iter_mut().enumerate() {
            let half = usize::from(plane > 0);
            let depth = self.s.depth[half];
            let (stride, size) = (self.width >> half, [w >> half, h >> half]);
            let mut used = [0; 2];
            let mut n = 0;
            for l in 0..2 {
                let Some(r) = refs[l] else { continue };
                let from = c.refs[l].get(r).copied().flatten().ok_or("a picture that is needed for a later one is missing")?;
                let one = if half == 0 { 4 } else { 8 };
                let at = [one * (x >> half) as i32 + i32::from(m.mv[l][0]), one * (y >> half) as i32 + i32::from(m.mv[l][1])];
                let piece = &mut self.pieces[n][..];
                if half == 0 {
                    motion::luma(&from.plane(0), at, size, depth, piece, 64);
                } else {
                    motion::chroma(&from.plane(plane), at, size, depth, piece, 64);
                }
                used[n] = l;
                n += 1;
            }
            let to = &mut to[(y >> half) * stride + (x >> half)..];
            let [a, b] = &*self.pieces;
            let weight = |w: &Weights, l: usize| w.of[l][refs[l].unwrap_or(0)][plane];
            match (&c.head.weights, n) {
                (None, 1) => motion::plain_one(a, 64, size, depth, to, stride),
                (None, _) => motion::plain_two([a, b], 64, size, depth, to, stride),
                (Some(w), 1) => motion::weighted_one(a, 64, size, depth, w.log[half], weight(w, used[0]), to, stride),
                (Some(w), _) => motion::weighted_two([a, b], 64, size, depth, w.log[half], [weight(w, 0), weight(w, 1)], to, stride),
            }
        }
        Ok(())
    }

    /// Clause 7.3.8.8. `chroma`: whether the block around this one has a residual in Cb and Cr.
    #[allow(clippy::too_many_arguments)]
    fn transform(&mut self, c: &Context<S>, cabac: &mut Cabac, cu: &Coding8, [x, y]: [usize; 2], base: [usize; 2], log: u32, depth: u32, index: usize, mut chroma: [bool; 2]) -> Done {
        let s = self.s;
        let forced = cu.intra && cu.split == Split::Quarters && depth == 0;
        let split = if log <= s.max_tb && log > s.min_tb && depth < cu.depth && !forced {
            cabac.split_transform(log)
        } else {
            log > s.max_tb || forced || s.inter_depth == 0 && !cu.intra && cu.split != Split::Whole && depth == 0
        };
        if log > 2 {
            for v in chroma.iter_mut().filter(|v| **v) {
                *v = cabac.coded_chroma(depth as usize);
            }
        }
        if split {
            if log <= 2 {
                return Err("a block is split too far");
            }
            let h = 1usize << (log - 1);
            for i in 0..4 {
                self.transform(c, cabac, cu, [x + i % 2 * h, y + i / 2 * h], [x, y], log - 1, depth + 1, i, chroma)?;
            }
            return Ok(());
        }
        let luma = if cu.intra || depth > 0 || chroma != [false; 2] { cabac.coded_luma(depth as usize) } else { true };
        if luma || chroma != [false; 2] {
            if self.p.cu_qp_delta.is_some() && self.delta.is_none() {
                let d = cabac.qp_delta()?;
                let half = 3 * (s.depth[0] as i32 - 8);
                if !(-26 - half..=25 + half).contains(&d) {
                    return Err("a quantisation parameter is out of range");
                }
                self.delta = Some(d);
                self.set_qp();
            }
        }
        // The luma block of four that this is in.
        let part = if cu.split == Split::Quarters { let h = 1 << (cu.log - 1); usize::from(x >= cu.x + h) + 2 * usize::from(y >= cu.y + h) } else { 0 };
        self.transform_block(c, cabac, cu, 0, [x, y], log, cu.modes[part], luma)?;
        let (at, log_chroma) = if log > 2 { ([x, y], log - 1) } else { (base, 2) };
        if log > 2 || index == 3 {
            for plane in 1..3 {
                self.transform_block(c, cabac, cu, plane, at.map(|v| v / 2), log_chroma, cu.chroma, chroma[plane - 1])?;
            }
        }
        self.outline(x, y, 1 << log, luma);
        Ok(())
    }

    /// One transform block of one plane, at samples of that plane: its intra prediction and its residual.
    #[allow(clippy::too_many_arguments)]
    fn transform_block(&mut self, c: &Context<S>, cabac: &mut Cabac, cu: &Coding8, plane: usize, [x, y]: [usize; 2], log: u32, mode: u8, coded: bool) -> Done {
        let half = usize::from(plane > 0);
        let stride = self.width >> half;
        let at = y * stride + x;
        let depth = self.s.depth[half];
        if cu.intra {
            let known = self.known([x << half, y << half], (1 << log) << half);
            let r = intra::Rules { mode, luma: plane == 0, depth, strong: self.s.strong_intra };
            let (p, unit) = (&mut self.planes[plane], 4 >> half);
            match log {
                2 => intra::block::<S, 4>(p, stride, at, known, unit, &r),
                3 => intra::block::<S, 8>(p, stride, at, known, unit, &r),
                4 => intra::block::<S, 16>(p, stride, at, known, unit, &r),
                _ => intra::block::<S, 32>(p, stride, at, known, unit, &r),
            }
        }
        if !coded {
            return Ok(());
        }
        let scan = match mode {
            6..=14 if cu.intra && (log == 2 || log == 3 && plane == 0) => 2,
            22..=30 if cu.intra && (log == 2 || log == 3 && plane == 0) => 1,
            _ => 0,
        };
        let rules = Coding { log, chroma: plane > 0, scan, bypass: cu.bypass, may_skip: self.p.transform_skip && log == 2, hiding: self.p.sign_hiding };
        let skip = cabac.residual(&rules, &mut self.levels)?;
        let more = 6 * (depth as i32 - 8);
        let qp = if plane == 0 { self.qp } else { chroma_qp((self.qp + c.head.chroma_qp[plane - 1]).clamp(-more, 57)) } + more;
        let how = if cu.bypass {
            How::Bypass
        } else if skip {
            How::Skip
        } else if cu.intra && plane == 0 && log == 2 {
            How::Sine
        } else {
            How::Cosine
        };
        let block = Block { log, how, qp, list: plane + if cu.intra { 0 } else { 3 }, depth };
        residual::add(&block, &self.levels, c.factors, &mut self.room, &mut self.planes[plane][at..], stride);
        Ok(())
    }

    /// Which 4x4 blocks along the left side and the top of a block of `n` luma samples may be used for its
    /// prediction, in the order of [`intra::Known`].
    fn known(&self, [x, y]: [usize; 2], n: usize) -> intra::Known {
        let k = n / 4;
        let (ix, iy, size) = (x as i32, y as i32, n as i32);
        let from = [x, y];
        let run = |count: usize| (1u64 << count) - 1;
        let mut known = 0;
        // Whole blocks of this size are either all there or not at all, but for the edge of the picture.
        if self.there(from, [ix - 1, iy + size]) {
            let count = k.min((self.height - y - n) / 4);
            known |= run(count) << (k - count);
        }
        if self.there(from, [ix - 1, iy]) {
            known |= run(k) << k;
        }
        if self.there(from, [ix - 1, iy - 1]) {
            known |= 1 << (2 * k);
        }
        if self.there(from, [ix, iy - 1]) {
            known |= run(k) << (2 * k + 1);
        }
        if self.there(from, [ix + size, iy - 1]) {
            known |= run(k.min((self.width - x - n) / 4)) << (3 * k + 1);
        }
        if self.p.const_intra {
            for i in (0..4 * k + 1).filter(|i| known >> i & 1 == 1).collect::<Vec<_>>() {
                let (nx, ny) = if i < 2 * k { (x - 1, y + 4 * (2 * k - 1 - i)) } else if i == 2 * k { (x - 1, y - 1) } else { (x + 4 * (i - 2 * k - 1), y - 1) };
                if !self.units[self.unit(nx, ny)].intra {
                    known &= !(1 << i);
                }
            }
        }
        known
    }

    /// Notes the edges on the left side and on top of a transform block (clauses 8.7.2.2 and 8.7.2.4).
    fn outline(&mut self, x: usize, y: usize, n: usize, coded: bool) {
        let (row, at) = (self.width / 4, self.small(x, y));
        if coded {
            for line in self.coded[at..].chunks_mut(row).take(n / 4) {
                line[..n / 4].fill(true);
            }
        }
        if self.slices.last().is_none_or(|s| s.off) {
            return;
        }
        for (way, back, along) in [(0, 1, row), (1, row, 1)] {
            let (place, start) = ([x, y][way], self.ctb[way]);
            if place % 8 != 0 || place == start && !self.around.smooth[way] {
                continue;
            }
            for q in (0..n / 4).map(|i| at + i * along) {
                let p = q - back;
                let intra = [p, q].iter().any(|&i| self.units[self.unit(i % row * 4, i / row * 4)].intra);
                self.edges[way][q] = if intra {
                    2
                } else {
                    u8::from(self.coded[p] || self.coded[q] || apart(&self.motion[p], &self.motion[q]))
                };
            }
        }
    }

    /// Notes the edges between the prediction blocks of an inter block (clause 8.7.2.3).
    fn outline_parts(&mut self, cu: &Coding8) {
        if self.slices.last().is_none_or(|s| s.off) {
            return;
        }
        let n = 1usize << cu.log;
        let place = |small_first: bool| if small_first { n / 4 } else { n - n / 4 };
        let at: [Option<usize>; 2] = match cu.split {
            Split::Whole => return,
            Split::Quarters => [Some(n / 2); 2],
            Split::Halves { across } => if across { [None, Some(n / 2)] } else { [Some(n / 2), None] },
            Split::Uneven { across, small_first } => {
                if across { [None, Some(place(small_first))] } else { [Some(place(small_first)), None] }
            }
        };
        let row = self.width / 4;
        for (way, at) in at.into_iter().enumerate() {
            let Some(at) = at.filter(|at| ([cu.x, cu.y][way] + at) % 8 == 0) else { continue };
            for i in (0..n).step_by(4) {
                let (q, back) = if way == 0 { (self.small(cu.x + at, cu.y + i), 1) } else { (self.small(cu.x + i, cu.y + at), row) };
                if self.edges[way][q] == 0 && apart(&self.motion[q - back], &self.motion[q]) {
                    self.edges[way][q] = 1;
                }
            }
        }
    }

    /// Runs the filters, and gives the picture.
    fn finish(mut self, order: i32, lists: &[Lists]) -> Picture<S> {
        let drawn = Drawn {
            width: self.width,
            height: self.height,
            depth: self.s.depth,
            ctb: self.s.ctb,
            units: &self.units,
            edges: &self.edges,
            slice: &self.slice,
            tile: &self.grid.tile,
            offsets: &self.offsets,
            slices: &self.slices,
            across_tiles: self.p.filter_tile_edges,
        };
        drawn.smooth(&mut self.planes);
        drawn.offset(&mut self.planes);
        let mut motion = Vec::with_capacity(self.width.div_ceil(16) * self.height.div_ceil(16));
        for y in (0..self.height).step_by(16) {
            for x in (0..self.width).step_by(16) {
                let slice = self.slice[(y >> self.s.ctb) * self.grid.width + (x >> self.s.ctb)];
                motion.push(Old::new(&self.motion[self.small(x, y)], &lists[usize::from(slice)]));
            }
        }
        Picture { planes: self.planes, width: self.width, order, motion }
    }
}

/// Whether two blocks move so differently that the edge between them shows (clause 8.7.2.4).
fn apart(p: &Motion, q: &Motion) -> bool {
    if p == q {
        return false;
    }
    let far = |a: usize, b: usize| (0..2).any(|i| (i32::from(p.mv[a][i]) - i32::from(q.mv[b][i])).abs() >= 4);
    let one = |m: &Motion| match m.refs.map(|r| r >= 0) {
        [true, true] => None,
        [first, _] => Some(usize::from(!first)),
    };
    match (one(p), one(q)) {
        (Some(a), Some(b)) => p.pictures[a] != q.pictures[b] || far(a, b),
        (None, None) => {
            let ([a, b], [c, d]) = (p.pictures, q.pictures);
            let (straight, crossed) = ((a, b) == (c, d), (a, b) == (d, c));
            let apart = !(straight && !far(0, 0) && !far(1, 1));
            apart && !(crossed && !far(0, 1) && !far(1, 0))
        }
        _ => true,
    }
}

/// The references of a slice (clause 8.3.4): their slots, order and kind, by list.
fn lists(near: &[Vec<Named>; 2], h: &Header) -> Result<[Vec<Named>; 2], String> {
    let mut out = [Vec::new(), Vec::new()];
    for (l, out) in out.iter_mut().enumerate().filter(|(l, _)| h.refs[*l] > 0) {
        let all = &near[l];
        if all.is_empty() {
            return Err("a picture that is needed for a later one is missing".into());
        }
        *out = match &h.order[l] {
            Some(places) => places.iter().map(|&i| all[i % all.len()]).collect(),
            None => all.iter().copied().cycle().take(h.refs[l]).collect(),
        };
    }
    Ok(out)
}

/// The pictures of one sample size.
struct Engine<S> {
    dpb: Dpb<Arc<Picture<S>>>,
    grid: Option<(u32, u32, u32, Tiles, Arc<Grid>)>,
}

impl<S: Sample> Engine<S> {
    fn new() -> Self {
        Self { dpb: Dpb::new(), grid: None }
    }

    fn decode(&mut self, sets: &Sets, h: &Slice, units: &[&[u8]], wanted: bool, full: bool) -> Result<Option<Coded<Shown>>, String> {
        let (p, s) = sets.of(h.pps)?;
        let Some((Turn { poc, entry }, near)) = self.dpb.next(sets, h, units)? else { return Ok(None) };
        if !wanted && s.unused(h) {
            return Ok(None);
        }
        let grid = self.grid(s, p)?;
        let out = self.draw(sets, s, p, &grid, h, units, poc, &near)?;
        let frame = if wanted && h.shown {
            Some(super::shown(&out.planes, out.width, s.window, s.depth, s.colour, full))
        } else {
            None
        };
        self.dpb.finish(Arc::new(out), poc);
        Ok(Some(Coded { frame, order: poc, first: entry, restart_after: false, reorder: s.reorder }))
    }

    fn grid(&mut self, s: &Sps, p: &Pps) -> Result<Arc<Grid>, String> {
        if let Some((w, h, ctb, tiles, g)) = &self.grid {
            if (*w, *h, *ctb) == (s.width, s.height, s.ctb) && *tiles == p.tiles {
                return Ok(g.clone());
            }
        }
        let g = Arc::new(Grid::new(s, &p.tiles)?);
        self.grid = Some((s.width, s.height, s.ctb, p.tiles.clone(), g.clone()));
        Ok(g)
    }

    // TODO(rusty-bends-overhaul): a picture that comes out has every coding tree block from exactly one slice.
    #[allow(clippy::too_many_arguments)]
    fn draw(&self, sets: &Sets, s: &Sps, p: &Pps, grid: &Grid, first: &Slice, units: &[&[u8]], poc: i32, near: &[Vec<Named>; 2]) -> Result<Picture<S>, String> {
        let until = Instant::now() + LIMIT;
        let mut canvas = Canvas::<S>::new(s, p, grid);
        let factors = Factors::new(s.scaling.as_ref().map(|own| p.scaling.as_ref().unwrap_or(own)));
        let mut kept = [contexts(0, 0); 2];
        let mut head: Option<Header> = None;
        let mut all: Vec<Lists> = Vec::new();
        let mut next = 0;
        for u in units {
            let data = payload(&u[2..])?;
            let segment = header::read(&data, [u[0], u[1]], sets)?;
            if grid.to_stream.get(segment.first).is_none_or(|&at| at as usize != next) {
                return Err("damaged HEVC: a slice is missing or out of order".into());
            }
            let fresh = segment.header.is_some();
            if let Some(mut h) = segment.header {
                h.filter.first = segment.first as u32;
                canvas.slices.push(h.filter.clone());
                all.push(self.numbers(&lists(near, &h)?));
                head = Some(h);
            }
            let (h, l) = head.as_ref().zip(all.last()).ok_or("damaged HEVC: a slice goes on that never began")?;
            let number = u16::try_from(all.len() - 1).map_err(|_| "too many slices")?;
            let c = self.context(s, p, h, number, l, poc, &factors)?;
            next = canvas.segment(&c, &data[segment.data..], next, fresh, &mut kept, until)?;
        }
        if next != grid.to_raster.len() {
            return Err("damaged HEVC: the picture is not complete".into());
        }
        Ok(canvas.finish(poc, &all))
    }

    /// The references in the form that vectors need. A missing picture has a number that no other has.
    fn numbers(&self, named: &[Vec<Named>; 2]) -> Lists {
        let mut out = Lists { count: named.each_ref().map(Vec::len), ..Lists::default() };
        for (l, list) in named.iter().enumerate() {
            for (i, &(slot, order, long)) in list.iter().enumerate() {
                (out.order[l][i], out.long[l][i]) = (order, long);
                out.picture[l][i] = slot.map_or(128 + 16 * l + i, |s| s) as u8;
            }
        }
        out
    }

    fn picture(&self, number: u8) -> Option<&Picture<S>> {
        self.dpb.slots.get(usize::from(number)).and_then(Option::as_ref).map(|r| &*r.frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn context<'a>(&'a self, s: &Sps, p: &Pps, head: &'a Header, number: u16, lists: &'a Lists, poc: i32, factors: &'a Factors) -> Result<Context<'a, S>, String> {
        let refs = [0, 1].map(|l| (0..lists.count[l]).map(|i| self.picture(lists.picture[l][i])).collect::<Vec<_>>());
        let collocated = if head.temporal && head.start.predicts != 2 {
            let [list, i] = head.collocated;
            let from = refs[list].get(i).copied().flatten().ok_or("a picture that is needed for a later one is missing")?;
            // (the list where a block has two references is the other one: clause 8.5.3.2.9)
            Some(Collocated { motion: &from.motion, order: from.order, list: 1 - list })
        } else {
            None
        };
        let only_back = (0..2).all(|l| lists.order[l][..lists.count[l]].iter().all(|&o| o <= poc));
        Ok(Context {
            head,
            number,
            refs,
            field: Field {
                lists,
                order: poc,
                two_lists: head.start.predicts == 0,
                merge_level: p.parallel_merge,
                candidates: head.candidates,
                collocated,
                only_back,
                width: s.width as i32,
                height: s.height as i32,
                ctb: s.ctb,
            },
            factors,
        })
    }
}

enum Depth {
    None,
    Eight(Engine<u8>),
    More(Engine<u16>),
}

/// One HEVC stream.
pub(super) struct Stream {
    sets: Sets,
    /// The size and depth of the pictures so far.
    shape: Option<(u32, u32, [u32; 2])>,
    engine: Depth,
}

impl Stream {
    pub fn new() -> Self {
        Self { sets: Sets::new(), shape: None, engine: Depth::None }
    }

    /// Decodes the next access unit. Refuses pictures that are larger than `most`, before any memory is
    /// taken for them. `full`: with all bits of deep samples.
    pub fn decode(&mut self, packet: &[u8], wanted: bool, most: (u32, u32), full: bool) -> Result<Option<Coded<Shown>>, String> {
        let Some((h, units)) = self.sets.read(packet)? else { return Ok(None) };
        let s = self.sets.of(h.pps)?.1;
        let shape = (s.width, s.height, s.depth);
        if self.shape != Some(shape) {
            if !h.random_access() {
                return Err("the stream does not start with a key frame".into());
            }
            if shape.0 > most.0 || shape.1 > most.1 {
                return Err(format!("HEVC of {}x{} pixels; the file allows {}x{}", shape.0, shape.1, most.0, most.1));
            }
            self.engine = if s.depth == [8; 2] { Depth::Eight(Engine::new()) } else { Depth::More(Engine::new()) };
            self.shape = Some(shape);
        }
        match &mut self.engine {
            Depth::Eight(e) => e.decode(&self.sets, &h, &units, wanted, full),
            Depth::More(e) => e.decode(&self.sets, &h, &units, wanted, full),
            Depth::None => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_come_in_the_order_of_a_z() {
        assert_eq!(ORDER[0][..6], [0, 1, 4, 5, 16, 17]);
        assert_eq!(ORDER[1][..3], [2, 3, 6]);
        assert_eq!(ORDER[15][15], 255);
    }

    /// The units of a small video, without start codes: both parameter sets, then the pictures.
    fn small() -> Vec<Vec<u8>> {
        let (t, file) = crate::media::soft::small_hevc([90, 60]);
        let pictures = t.samples.iter().map(|s| file[s.offset + 4..s.offset + s.size].to_vec());
        [t.params.sps[0].clone(), t.params.pps[0].clone()].into_iter().chain(pictures).collect()
    }

    fn decoded(units: &[Vec<u8>], most: (u32, u32)) -> Result<Vec<Shown>, String> {
        let packet: Vec<u8> = units.iter().flat_map(|u| [&[0, 0, 1][..], u].concat()).collect();
        Ok(Stream::new().decode(&packet, true, most, false)?.and_then(|c| c.frame).into_iter().collect())
    }

    // TODO(rusty-bends-overhaul): a damaged picture is an error or a picture of the announced size.
    #[test]
    fn a_changed_bit_costs_no_more_than_the_picture() {
        let good = &small()[..3];
        assert_eq!(decoded(good, (32, 32)).unwrap()[0].samples[..1024], [90; 1024]);
        let mut refused = 0;
        // (the samples of the blocks may have any value)
        let places = (0..good[0].len()).map(|i| (0, i)).chain((0..good[1].len()).map(|i| (1, i)));
        let heads = [0, 5, 389, 773, 1157, 1541].into_iter().flat_map(|at| (at..at + 5).map(|i| (2, i)));
        for (unit, byte) in places.chain(heads) {
            for bit in 0..8 {
                let mut bad = good.to_vec();
                bad[unit][byte] ^= 1 << bit;
                match decoded(&bad, (32, 32)) {
                    Ok(shown) => assert!(shown.iter().all(|p| p.width <= 32 && p.height <= 32)),
                    Err(_) => refused += 1,
                }
            }
        }
        assert!(refused > 200, "{refused}");
    }

    #[test]
    fn a_picture_must_be_whole_and_fit() {
        let good = small();
        let error = |units: &[Vec<u8>], most| decoded(units, most).err().unwrap();
        assert!(error(&good[..3], (32, 16)).contains("the file allows"));
        // 4112x16 and 16x4112: refused where the size is read, whatever the file allows.
        for size in [[0x00, 0x80, 0x88, 0x45], [0x88, 0x00, 0x40, 0x45]] {
            let mut large = good[..3].to_vec();
            large[0] = [&good[0][..19], &size, &[0xfd, 0x6f, 0x08, 0x20]].concat();
            assert!(error(&large, (u32::MAX, u32::MAX)).ends_with("is above 4096"));
        }
        // Every length of the last unit but the whole one. (Its last two bytes hold the end of the slice.)
        for len in (3..good[2].len() - 2).step_by(7) {
            let mut cut = good[..3].to_vec();
            cut[2].truncate(len);
            assert!(decoded(&cut, (32, 32)).is_err(), "{len}");
        }
        assert!(error(&good, (32, 32)).contains("two pictures"));
        assert!(error(&good[1..3], (32, 32)).contains("missing SPS"));
    }

    #[test]
    fn edges_show_where_motion_differs() {
        let m = |mv: [[i16; 2]; 2], refs: [i8; 2], pictures: [u8; 2]| Motion { mv, refs, pictures };
        let none = u8::MAX;
        let a = m([[0, 0], [0, 0]], [0, -1], [3, none]);
        assert!(!apart(&a, &a));
        // The same picture by the other list.
        assert!(!apart(&a, &m([[0, 0], [3, 3]], [-1, 1], [none, 3])));
        assert!(apart(&a, &m([[0, 0], [4, 0]], [-1, 1], [none, 3])));
        assert!(apart(&a, &m([[0, 0], [0, 0]], [1, -1], [2, none])));
        let two = m([[0, 0], [8, 8]], [0, 0], [3, 4]);
        assert!(apart(&a, &two));
        assert!(!apart(&two, &m([[8, 8], [0, 0]], [1, 1], [4, 3])));
        assert!(apart(&two, &m([[0, 0], [8, 8]], [1, 1], [4, 3])));
        // Twice the same picture: either way round will do.
        let same = m([[0, 0], [8, 8]], [0, 0], [3, 3]);
        assert!(!apart(&same, &m([[8, 8], [0, 0]], [0, 0], [3, 3])));
        assert!(apart(&same, &m([[8, 8], [8, 8]], [0, 0], [3, 3])));
    }
}
