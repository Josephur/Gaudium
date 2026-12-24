//! H.264 on the processor (ITU-T H.264, clause 8): frame pictures in 4:2:0 or grey, 8 or 10 bits, both
//! entropy codings.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::h264_filter::{self as filter, chroma_qp, Edges, Info};
use super::h264_intra::{self as intra, Near};
use super::h264_motion as motion;
use super::h264_reader::{self as reader, Kind, Macroblock, BLOCK, CB, CHROMA_DC_BIT, LUMA_DC_BIT};
use super::h264_residual::{self as residual, Scale};
use super::h264_vectors::{self as vectors, Around, Motion, Sources};
use super::{Plane, Sample, Shown};
use crate::media::native::bits::payload;
use crate::media::native::h264::{rules, Dpb, Pps, Scaling, Sets, Slice, Sps, Weights};
use crate::media::native::Coded;

/// Longest time for one picture.
const LIMIT: Duration = Duration::from_secs(20);

/// A finished picture.
pub(in crate::media) struct Picture<S> {
    /// Luma, Cb and Cr in the coded size, rows without a gap; no chroma in a grey picture.
    planes: [Vec<S>; 3],
    width_mbs: usize,
    motion: Vec<Motion>,
    id: u32,
}

impl<S: Sample> Picture<S> {
    fn new(s: &Sps, id: u32) -> Self {
        let mbs = (s.width_mbs * s.height_mbs) as usize;
        let chroma = if s.grey { 0 } else { 64 * mbs };
        Self {
            planes: [256 * mbs, chroma, chroma].map(|n| vec![S::default(); n]),
            width_mbs: s.width_mbs as usize,
            motion: vec![Motion::NONE; mbs],
            id,
        }
    }

    fn plane(&self, i: usize) -> Plane<'_, S> {
        let width = self.width_mbs * if i == 0 { 16 } else { 8 };
        Plane { data: &self.planes[i], stride: width, width, height: self.planes[i].len() / width }
    }

    fn shown(&self, s: &Sps, full: bool) -> Result<Shown, String> {
        Ok(super::shown(&self.planes, 16 * self.width_mbs, s.window()?, [s.depth; 2], s.colour, full))
    }
}

/// How predictions are weighted.
enum Weighting<'a> {
    Plain,
    Sent(&'a Weights),
    /// For each pair of references.
    ByOrder(Vec<Vec<[i32; 2]>>),
}

/// What all macroblocks of a slice need.
struct Context<'a, S> {
    number: u16,
    first: usize,
    refs: [Vec<Option<&'a Picture<S>>>; 2],
    sources: Sources<'a>,
    weighting: Weighting<'a>,
    scale: Scale,
    chroma_qp: [i32; 2],
    const_intra: bool,
}

/// A picture while it is drawn.
struct Canvas<S> {
    out: Picture<S>,
    info: Vec<Info>,
    depth: u32,
    grey: bool,
}

impl<S: Sample> Canvas<S> {
    fn macroblock(&mut self, c: &Context<S>, at: usize, mb: &mut Macroblock) -> Result<(), String> {
        let w = self.out.width_mbs;
        let x = at % w;
        let mine = |back: usize, there: bool| (there && at >= c.first + back).then(|| at - back);
        let around =
            Around { left: mine(1, x > 0), above: mine(w, true), right: mine(w - 1, x + 1 < w && w > 1), corner: mine(w + 1, x > 0) };
        let is_intra = matches!(mb.kind, Kind::Blocks | Kind::Whole(_) | Kind::Raw);
        self.info[at] = Info {
            qp: if mb.kind == Kind::Raw { 0 } else { mb.qp as i8 },
            slice: c.number,
            intra: is_intra,
            large: mb.large,
            coded: mb.coded as u16,
        };
        if mb.kind == Kind::Raw {
            self.raw(at, mb);
            return Ok(());
        }
        if is_intra {
            let usable = |n: Option<usize>| n.is_some_and(|n| !c.const_intra || self.info[n].intra);
            let near = Near {
                left: usable(around.left),
                above: usable(around.above),
                corner: usable(around.corner),
                right: usable(around.right),
            };
            self.intra(c, at, mb, near);
        } else {
            self.out.motion[at] = vectors::derive(&c.sources, &self.out.motion, &around, at, mb)?;
            self.compensate(c, at)?;
            self.luma(c, at, mb, false);
        }
        if !self.grey {
            self.chroma(c, at, mb, is_intra);
        }
        Ok(())
    }

    /// The first sample of macroblock `at`, and the length of a row, in a plane.
    fn place(&self, plane: usize, at: usize) -> (usize, usize) {
        let w = self.out.width_mbs;
        let side = if plane == 0 { 16 } else { 8 };
        (side * (at / w * side * w + at % w), side * w)
    }

    fn raw(&mut self, at: usize, mb: &mut Macroblock) {
        for plane in 0..if self.grey { 1 } else { 3 } {
            let (to, stride) = self.place(plane, at);
            let (from, side) = [(0, 16), (256, 8), (320, 8)][plane];
            for (y, row) in mb.levels[from..from + side * side].chunks_exact(side).enumerate() {
                for (s, &v) in self.out.planes[plane][to + y * stride..].iter_mut().zip(row) {
                    *s = S::put(v);
                }
            }
        }
        mb.levels = [0; 384];
    }

    fn intra(&mut self, c: &Context<S>, at: usize, mb: &mut Macroblock, near: Near) {
        let (to, stride) = self.place(0, at);
        let depth = self.depth;
        if let Kind::Whole(mode) = mb.kind {
            intra::whole(&mut self.out.planes[0], stride, to, mode, near, depth);
            let qp = self.qp(mb.qp);
            let scale = c.scale.small(true, 0, qp);
            let dc = if mb.coded >> LUMA_DC_BIT & 1 == 1 { residual::luma_dc(&mb.luma_dc, scale[0]) } else { [0; 16] };
            for (i, (x, y)) in BLOCK.into_iter().enumerate() {
                let dc = dc[4 * y + x];
                if dc != 0 || mb.coded >> (4 * y + x) & 1 == 1 {
                    let to = &mut self.out.planes[0][to + 4 * (y * stride + x)..];
                    residual::small(block(&mut mb.levels, 16 * i), scale, Some(dc), to, stride, depth);
                }
            }
            return;
        }
        let size = if mb.large { 2 } else { 1 };
        for (i, (x, y)) in BLOCK.into_iter().enumerate().step_by(size * size) {
            // The block above to the right is there if it comes earlier in the coding order.
            let right = match (x + size, y) {
                (4, 0) => near.right,
                (_, 0) => near.above,
                (4, _) => false,
                (r, y) => BLOCK.iter().position(|&b| b == (r, y - 1)).is_some_and(|n| n < i),
            };
            let corner = match (x, y) {
                (0, 0) => near.corner,
                (_, 0) => near.above,
                (0, _) => near.left,
                _ => true,
            };
            let near = Near { left: x > 0 || near.left, above: y > 0 || near.above, corner, right };
            let to = to + 4 * (y * stride + x);
            let mode = mb.modes[4 * y + x];
            if mb.large {
                intra::block::<S, 8>(&mut self.out.planes[0], stride, to, mode, near, depth);
            } else {
                intra::block::<S, 4>(&mut self.out.planes[0], stride, to, mode, near, depth);
            }
            self.luma_block(c, at, mb, true, i);
        }
    }

    /// The QP counted from the lowest one of the bit depth.
    fn qp(&self, qp: i32) -> usize {
        (qp + 6 * (self.depth as i32 - 8)) as usize
    }

    fn luma(&mut self, c: &Context<S>, at: usize, mb: &mut Macroblock, intra: bool) {
        for i in (0..16).step_by(if mb.large { 4 } else { 1 }) {
            self.luma_block(c, at, mb, intra, i);
        }
    }

    /// Adds the coefficients of the block that is number `i` in coding order.
    fn luma_block(&mut self, c: &Context<S>, at: usize, mb: &mut Macroblock, intra: bool, i: usize) {
        let (x, y) = BLOCK[i];
        if mb.coded >> (4 * y + x) & 1 == 0 {
            return;
        }
        let (to, stride) = self.place(0, at);
        let to = &mut self.out.planes[0][to + 4 * (y * stride + x)..];
        let qp = (mb.qp + 6 * (self.depth as i32 - 8)) as usize;
        if mb.large {
            residual::large(block(&mut mb.levels, 16 * i), c.scale.large(intra, qp), to, stride, self.depth);
        } else {
            residual::small(block(&mut mb.levels, 16 * i), c.scale.small(intra, 0, qp), None, to, stride, self.depth);
        }
    }

    fn chroma(&mut self, c: &Context<S>, at: usize, mb: &mut Macroblock, is_intra: bool) {
        let extra = 6 * (self.depth as i32 - 8);
        for plane in 1..3 {
            let (to, stride) = self.place(plane, at);
            if is_intra {
                let w = self.out.width_mbs;
                let mine = |back: usize, there: bool| there && at >= c.first + back && (!c.const_intra || self.info[at - back].intra);
                let near = Near { left: mine(1, at % w > 0), above: mine(w, true), corner: false, right: false };
                intra::chroma(&mut self.out.planes[plane], stride, to, mb.chroma_mode, near, self.depth);
            }
            let first = CB as usize + 4 * (plane - 1);
            let has_dc = mb.coded >> (CHROMA_DC_BIT as usize + plane - 1) & 1 == 1;
            if !has_dc && mb.coded >> first & 15 == 0 {
                continue;
            }
            let qp = chroma_qp((mb.qp + c.chroma_qp[plane - 1]).clamp(-extra, 51));
            let scale = c.scale.small(is_intra, plane, self.qp(qp));
            let dc = if has_dc { residual::chroma_dc(&mb.chroma_dc[plane - 1], scale[0]) } else { [0; 4] };
            for (b, dc) in dc.into_iter().enumerate() {
                if dc != 0 || mb.coded >> (first + b) & 1 == 1 {
                    let to = &mut self.out.planes[plane][to + 4 * (b / 2 * stride + b % 2)..];
                    residual::small(block(&mut mb.levels, 16 * (first + b)), scale, Some(dc), to, stride, self.depth);
                }
            }
        }
    }

    /// Draws the predictions of an inter macroblock in pieces of one motion.
    fn compensate(&mut self, c: &Context<S>, at: usize) -> Result<(), String> {
        let m = self.out.motion[at];
        let same = |b: usize, other: usize| {
            let quarter = |b: usize| b / 8 * 2 + b % 4 / 2;
            (0..2).all(|l| m.mv[l][b] == m.mv[l][other] && m.refs[l][quarter(b)] == m.refs[l][quarter(other)])
        };
        if (1..16).all(|b| same(0, b)) {
            return self.piece(c, at, &m, [0, 0, 16, 16]);
        }
        for q in 0..4 {
            let first = q / 2 * 8 + q % 2 * 2;
            let (x, y) = (q % 2 * 8, q / 2 * 8);
            if [1, 4, 5].iter().all(|i| same(first, first + i)) {
                self.piece(c, at, &m, [x, y, 8, 8])?;
            } else {
                for i in 0..4 {
                    self.piece(c, at, &m, [x + i % 2 * 4, y + i / 2 * 4, 4, 4])?;
                }
            }
        }
        Ok(())
    }

    fn piece(&mut self, c: &Context<S>, at: usize, m: &Motion, [x, y, w, h]: [usize; 4]) -> Result<(), String> {
        let (b, q) = (y / 4 * 4 + x / 4, y / 8 * 2 + x / 8);
        let mbs = self.out.width_mbs;
        let refs = [0, 1].map(|l| usize::try_from(m.refs[l][q]).ok());
        let lists: Vec<(usize, usize)> = (0..2).filter_map(|l| refs[l].map(|r| (l, r))).collect();
        let mut other = [S::default(); 256];
        for plane in 0..if self.grey { 1 } else { 3 } {
            let (to, stride) = self.place(plane, at);
            let shift = usize::from(plane > 0);
            let (x, y, size) = (x >> shift, y >> shift, [w >> shift, h >> shift]);
            let to = to + y * stride + x;
            let (px, py) = (at % mbs * (16 >> shift) + x, at / mbs * (16 >> shift) + y);
            for (k, &(l, r)) in lists.iter().enumerate() {
                let from = c.refs[l].get(r).copied().flatten().ok_or("a picture that is needed for a later one is missing")?;
                let (to, stride) = if k == 0 { (&mut self.out.planes[plane][to..], stride) } else { (&mut other[..], 16) };
                let one = if plane == 0 { 4 } else { 8 };
                let place = [0, 1].map(|a| one * [px, py][a] as i32 + i32::from(m.mv[l][b][a]));
                if plane == 0 {
                    motion::luma(&from.plane(0), place, size, self.depth, to, stride);
                } else {
                    motion::chroma(&from.plane(plane), place, size, to, stride);
                }
            }
            let to = &mut self.out.planes[plane][to..];
            match (&c.weighting, refs) {
                (Weighting::Sent(s), [Some(a), Some(b)]) => {
                    let ([w0, o0], [w1, o1]) = (s.of[0][a][plane], s.of[1][b][plane]);
                    motion::weight_two(to, stride, &other, 16, size, s.log[shift], [w0, w1], [o0, o1], self.depth);
                }
                (Weighting::ByOrder(t), [Some(a), Some(b)]) => {
                    motion::weight_two(to, stride, &other, 16, size, 5, t[a][b], [0; 2], self.depth);
                }
                (_, [Some(_), Some(_)]) => motion::average(to, stride, &other, 16, size),
                (Weighting::Sent(s), _) => {
                    let (l, r) = lists[0];
                    let [weight, offset] = s.of[l][r][plane];
                    if (weight, offset) != (1 << s.log[shift], 0) {
                        motion::weight_one(to, stride, size, s.log[shift], weight, offset, self.depth);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// The `N` coefficients from `at` on.
fn block<const N: usize>(levels: &mut [i32; 384], at: usize) -> &mut [i32; N] {
    (&mut levels[at..at + N]).try_into().unwrap()
}

/// The pictures of one bit depth.
struct Engine<S> {
    dpb: Dpb<Arc<Picture<S>>>,
    pictures: u32,
}

impl<S: Sample> Engine<S> {
    fn new() -> Self {
        Self { dpb: Dpb::new(), pictures: 0 }
    }

    fn decode(&mut self, sets: &Sets, s: &Sps, h: &Slice, units: &[&[u8]], wanted: bool, full: bool) -> Result<Option<Coded<Shown>>, String> {
        if h.idr {
            self.dpb = Dpb::new();
        }
        self.dpb.fill_gap(s, h);
        let poc = self.dpb.order(s, h);
        self.pictures += 1;
        let mut out = Picture::new(s, self.pictures);
        if h.reference || wanted {
            out = self.draw(sets, s, h, units, poc[0].min(poc[1]), out)?;
        }
        let frame = if wanted { Some(out.shown(s, full)?) } else { None };
        let reset = self.dpb.finish(s, h, poc, Arc::new(out));
        Ok(Some(Coded { frame, order: poc[0].min(poc[1]), first: h.idr || reset, restart_after: reset, reorder: s.reorder }))
    }

    // TODO(rusty-bends-overhaul): a picture that comes out has every macroblock from exactly one slice.
    fn draw(&self, sets: &Sets, s: &Sps, first: &Slice, units: &[&[u8]], order: i32, out: Picture<S>) -> Result<Picture<S>, String> {
        let until = Instant::now() + LIMIT;
        let all = out.motion.len();
        let mut canvas = Canvas { out, info: vec![Info::default(); all], depth: s.depth, grey: s.grey };
        let mut edges = Vec::new();
        let mut next = 0;
        for u in units {
            let h = Slice::read(u, &sets.sps, &sets.pps)?;
            if h.redundant {
                continue;
            }
            let p = sets.pps[h.pps].as_ref().ok_or("missing PPS")?;
            let same = |h: &Slice| (h.idr, h.reference, h.frame_num, h.idr_pic_id, h.poc_lsb, h.delta_poc);
            if same(&h) != same(first) || h.marking != first.marking || p.sps != sets.pps[first.pps].as_ref().map_or(0, |p| p.sps) {
                return Err("damaged H.264: the slices of a picture do not agree".into());
            }
            if h.start.first_mb != next {
                return Err("damaged H.264: a slice is missing or out of order".into());
            }
            let number = u16::try_from(edges.len()).map_err(|_| "too many slices")?;
            let slots = self.dpb.named(s, &h, order);
            let c = self.context(s, p, &h, number, &slots, order);
            edges.push(Edges { filter: h.filter, chroma_qp: p.chroma_qp });
            next = reader::slice(&payload(&u[1..])?, &rules(s, p, until), &h.start, |at, mb| canvas.macroblock(&c, at, mb))?;
        }
        if next != all {
            return Err("damaged H.264: the picture is not complete".into());
        }
        let Canvas { mut out, info, .. } = canvas;
        filter::picture(&mut out.planes, out.width_mbs, s.depth, &info, &out.motion, &edges);
        Ok(out)
    }

    fn context<'a>(&'a self, s: &Sps, p: &Pps, h: &'a Slice, number: u16, slots: &[Vec<Option<usize>>; 2], order: i32) -> Context<'a, S> {
        let of = |slot: &Option<usize>| slot.and_then(|i| self.dpb.slots[i].as_ref());
        let refs = slots.each_ref().map(|l| l.iter().map(|i| of(i).map(|r| &*r.frame)).collect::<Vec<_>>());
        // Picture order, and whether it is a long-term reference.
        let orders = slots.each_ref().map(|l| l.iter().map(|i| of(i).map_or((0, false), |r| (r.poc[0].min(r.poc[1]), r.long.is_some()))).collect::<Vec<_>>());
        let b = h.start.kind == 1;
        let distance = match orders[1].first().filter(|_| b && !h.spatial) {
            Some(&(to, _)) => orders[0].iter().map(|&(from, long)| if long { None } else { vectors::distance(order, from, to) }).collect(),
            None => Vec::new(),
        };
        let other = refs[1].first().copied().flatten().map(|r| (&r.motion[..], !orders[1][0].1));
        let weighting = match &h.weights {
            Some(w) => Weighting::Sent(w),
            None if b && p.weight_bipred == 2 => Weighting::ByOrder(
                orders[0].iter().map(|a| orders[1].iter().map(|b| motion::implicit_weights(order, [a.0, b.0], a.1 || b.1)).collect()).collect(),
            ),
            None => Weighting::Plain,
        };
        Context {
            number,
            first: h.start.first_mb,
            sources: Sources {
                of: refs.each_ref().map(|l| l.iter().map(|r| r.map(|r| r.id)).collect()),
                spatial: h.spatial,
                corners: s.direct_8x8,
                other,
                distance,
            },
            refs,
            weighting,
            scale: Scale::new(p.scaling.as_ref().or(s.scaling.as_ref()).unwrap_or(&Scaling::FLAT), s.depth),
            chroma_qp: p.chroma_qp,
            const_intra: p.const_intra,
        }
    }
}

enum Depth {
    None,
    Eight(Engine<u8>),
    More(Engine<u16>),
}

/// One H.264 stream.
pub(super) struct Stream {
    sets: Sets,
    /// The size and depth of the pictures so far.
    shape: Option<(u32, u32, u32)>,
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
        let pps = self.sets.pps[h.pps].as_ref().ok_or("missing PPS")?;
        let s = self.sets.sps[pps.sps].clone().ok_or("missing SPS")?;
        let shape = (16 * s.width_mbs, 16 * s.height_mbs, s.depth);
        if self.shape != Some(shape) {
            if !h.idr {
                return Err("the stream does not start with a key frame".into());
            }
            if shape.0 > most.0 || shape.1 > most.1 {
                return Err(format!("H.264 of {}x{} pixels; the file allows {}x{}", shape.0, shape.1, most.0, most.1));
            }
            self.engine = if s.depth == 8 { Depth::Eight(Engine::new()) } else { Depth::More(Engine::new()) };
            self.shape = Some(shape);
        }
        match &mut self.engine {
            Depth::Eight(e) => e.decode(&self.sets, &s, &h, &units, wanted, full),
            Depth::More(e) => e.decode(&self.sets, &s, &h, &units, wanted, full),
            Depth::None => Ok(None),
        }
    }
}
