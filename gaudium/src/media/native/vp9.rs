//! VP9 streams: picks the references, writes the register image of each frame, and carries the
//! probabilities from one frame to the next.

use std::sync::Arc;

use super::mem::{DmaBuf, ALIGN};
use super::picture::{Frame, Frames, Raster, Shape, Window};
use super::regs::{self, base, vp9 as f, Field, Regs};
use super::vp9_header::{self as header, Format, Header, Kept, Kind as FrameKind, Reset, Segmentation};
use super::vp9_probs::{self as probs, Counts, Kind, Modes, PerCoef, Probs};
use super::vp9_tables::{DEFAULT, KF_PARTITION, KF_UV_MODE, KF_Y_MODE};
use super::{Coded, Host};
use crate::media::{Colour, MediaFrame};

/// With a side of 64 pixels or less the core stalls. Up to 74 it predicts slightly wrong samples where
/// a block looks past the edge of a reference. From 76 on all is exact (measured; 75 was not tried).
const SMALL: u32 = 75;
/// The table memory: probabilities for the core, what it counted, the sizes of the tiles.
const PROB_BYTES: usize = 0xea0;
const COUNTS: usize = PROB_BYTES.next_multiple_of(ALIGN);
const COUNT_BYTES: usize = 0x33d0;
const TILES: usize = (COUNTS + COUNT_BYTES).next_multiple_of(ALIGN);
const TILE_BYTES: usize = 64 * 4 * 4;
const TABLE_BYTES: usize = TILES + TILE_BYTES;

/// Where the core looks for the last, the golden and the alternative reference.
const PLACES: [usize; 3] = [0, 4, 5];

/// A decoded picture that a slot of the stream holds.
#[derive(Clone)]
struct Ref {
    frame: Arc<Frame>,
    /// The same picture as the output unit wrote it: the stream may ask to show it later.
    raster: Arc<Raster>,
    width: u32,
    height: u32,
    format: Format,
}

/// What the next frame needs to know about the one before it.
struct Last {
    frame: Arc<Frame>,
    size: (u32, u32),
    shown: bool,
    key: bool,
    inter: bool,
}

/// The segment of every 8x8 block, as the last frame that sent one left it, and room for the next.
struct Maps {
    buf: DmaBuf,
    one: usize,
    size: (u32, u32),
    second: bool,
}

pub(super) struct Stream {
    kept: Kept,
    saved: [Probs; 4],
    slots: [Option<Ref>; 8],
    last: Option<Last>,
    maps: Option<Maps>,
    frames: Option<Frames>,
    rasters: Vec<Arc<Raster>>,
    started: bool,
}

fn colour(f: Format) -> Colour {
    // The matrix numbers that other video streams use.
    let matrix = match f.space {
        2 => 1,
        5 => 9,
        _ => 6,
    };
    Colour::of_video(matrix, f.full)
}

/// Writes the probabilities where the core reads them. Of nine probabilities the last one stands
/// apart, and rows of three fill four bytes.
// TODO(rusty-bends-overhaul): the parts do not overlap and end below PROB_BYTES.
fn write_probs(p: &Probs, seg: &Segmentation, to: &mut [u8]) {
    let mut put = |at: usize, v: &[u8]| to[at..at + v.len()].copy_from_slice(v);
    let nine = |put: &mut dyn FnMut(usize, &[u8]), at: usize, ninth: usize, i: usize, v: &[u8; 9]| {
        put(at + 8 * i, &v[..8]);
        put(ninth + i, &v[8..]);
    };
    KF_Y_MODE.iter().flatten().enumerate().for_each(|(i, v)| nine(&mut put, 0, 0x320, i, v));
    KF_UV_MODE.iter().enumerate().for_each(|(i, v)| nine(&mut put, 0x3a0, 0x3f0, i, v));
    p.uv_mode.iter().enumerate().for_each(|(i, v)| nine(&mut put, 0x420, 0x520, i, v));
    p.y_mode.iter().enumerate().for_each(|(i, v)| nine(&mut put, 0x480, 0x47c, i, v));
    put(0x387, &seg.tree);
    put(0x38e, &seg.pred);
    p.inter_mode.iter().enumerate().for_each(|(i, v)| put(0x400 + 4 * i, v));
    put(0x41c, &p.is_inter);
    for ctx in 0..2 {
        put(0x470 + ctx, &p.tx[1][ctx][..1]);
        put(0x472 + 2 * ctx, &p.tx[2][ctx][..2]);
        put(0x476 + 3 * ctx, &p.tx[3][ctx]);
    }
    KF_PARTITION.iter().chain(&p.partition).enumerate().for_each(|(i, v)| put(0x4a0 + 4 * i, v));
    put(0x52a, p.interp_filter.as_flattened());
    put(0x532, &p.comp_mode);
    put(0x537, &p.skip);
    put(0x53b, &p.mv_joint);
    put(0x53e, &p.mv_sign);
    put(0x540, &p.mv_class0_bit);
    put(0x542, p.mv_fr.as_flattened());
    put(0x548, &p.mv_class0_hp);
    put(0x54a, &p.mv_hp);
    put(0x54c, p.mv_class.as_flattened());
    put(0x560, p.mv_class0_fr.as_flattened().as_flattened());
    put(0x56c, p.mv_bits.as_flattened());
    put(0x580, p.single_ref.as_flattened());
    put(0x58a, &p.comp_ref);
    let coef = p.coef.as_flattened().as_flattened().as_flattened().as_flattened();
    coef.iter().enumerate().for_each(|(i, v)| put(0x5a0 + 4 * i, v));
}

/// Reads what the core counted, one kind of symbol behind the other.
fn read_counts(from: &[u8]) -> Counts {
    let mut at = from.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let mut c = Counts::default();
    let mut take = |to: &mut [u32]| to.iter_mut().for_each(|v| *v = at.next().unwrap_or(0));
    take(c.inter_mode.as_flattened_mut().as_flattened_mut());
    take(c.y_mode.as_flattened_mut());
    take(c.uv_mode.as_flattened_mut());
    take(c.partition.as_flattened_mut());
    take(c.interp_filter.as_flattened_mut());
    take(c.is_inter.as_flattened_mut());
    take(c.comp_mode.as_flattened_mut());
    take(c.single_ref.as_flattened_mut().as_flattened_mut());
    take(c.comp_ref.as_flattened_mut());
    take(c.tx[3].as_flattened_mut());
    c.tx[2].iter_mut().for_each(|t| take(&mut t[..3]));
    c.tx[1].iter_mut().for_each(|t| take(&mut t[..2]));
    take(c.skip.as_flattened_mut());
    take(&mut c.mv_joint);
    take(c.mv_sign.as_flattened_mut());
    take(c.mv_class.as_flattened_mut());
    take(c.mv_class0_bit.as_flattened_mut());
    take(c.mv_bits.as_flattened_mut().as_flattened_mut());
    take(c.mv_class0_fr.as_flattened_mut().as_flattened_mut());
    take(c.mv_fr.as_flattened_mut());
    take(c.mv_class0_hp.as_flattened_mut());
    take(c.mv_hp.as_flattened_mut());
    // Zero, one, more than one, and no more coefficients.
    let mut tokens = [[0u32; 4]; 576];
    take(tokens.as_flattened_mut());
    let mut asked = [0u32; 576];
    take(&mut asked);
    fn flat<T>(v: &mut PerCoef<T>) -> &mut [T] {
        v.as_flattened_mut().as_flattened_mut().as_flattened_mut().as_flattened_mut()
    }
    for (to, t) in flat(&mut c.token).iter_mut().zip(&tokens) {
        *to = [t[0], t[1], t[2]];
    }
    for (to, (t, n)) in flat(&mut c.more).iter_mut().zip(tokens.iter().zip(asked)) {
        *to = [t[3], n.saturating_sub(t[3])];
    }
    c
}

/// The data of the tiles without those that hold no block: the core is given the others only.
// TODO(rusty-bends-overhaul): every tile that is kept lies inside `data`.
fn tiles(h: &Header, data: &[u8]) -> Result<(Vec<u8>, Vec<u32>, Vec<u32>), String> {
    let (cols, rows) = h.tile_sizes();
    let count = cols.len() * rows.len();
    let mut out = Vec::with_capacity(data.len());
    let mut rest = data;
    for (i, (r, c)) in rows.iter().flat_map(|r| cols.iter().map(move |c| (r, c))).enumerate() {
        let short = || format!("tile {i} of a VP9 frame ends early");
        let tile = if i + 1 == count {
            std::mem::take(&mut rest)
        } else {
            let (size, more) = rest.split_first_chunk::<4>().ok_or_else(short)?;
            let (tile, more) = more.split_at_checked(u32::from_be_bytes(*size) as usize).ok_or_else(short)?;
            rest = more;
            tile
        };
        if tile.is_empty() {
            return Err(short());
        }
        if *r > 0 && *c > 0 {
            if i + 1 < count {
                out.extend((tile.len() as u32).to_be_bytes());
            }
            out.extend_from_slice(tile);
        }
    }
    let some = |v: Vec<u32>| v.into_iter().filter(|n| *n > 0).collect();
    Ok((out, some(cols), some(rows)))
}

/// The word of segment `i`: its quantizer and filter level, the frame's own unless it has others,
/// the one reference it may use, and whether it is skipped.
fn segment(h: &Header, kept: &Kept, i: usize) -> [u32; 4] {
    let mut s = [h.q, h.level, 0, 0];
    if h.segmentation.enabled {
        let own = kept.segments[i].feature;
        for (v, (most, own)) in s.iter_mut().zip([255, 63].into_iter().zip(own)) {
            if let Some(x) = own {
                *v = if kept.absolute { x } else { *v as i32 + x }.clamp(0, most) as u32;
            }
        }
        s[2] = own[2].map_or(0, |r| r as u32 + 1);
        s[3] = u32::from(own[3].is_some());
    }
    s
}

impl Maps {
    fn new(host: &Host, h: &Header) -> Result<Self, String> {
        let (w, rows) = h.superblocks();
        // Half a byte for each 8x8 block.
        let one = (w as usize * rows as usize * 32).next_multiple_of(ALIGN);
        let mut buf = DmaBuf::new(host.mem(), 2 * one)?;
        buf.bytes_mut().fill(0);
        Ok(Self { buf, one, size: (h.width, h.height), second: false })
    }
}

impl Stream {
    pub fn new() -> Self {
        Self {
            kept: Kept::new(),
            saved: [DEFAULT; 4],
            slots: [const { None }; 8],
            last: None,
            maps: None,
            frames: None,
            rasters: Vec::new(),
            started: false,
        }
    }

    /// Decodes one packet: usually one picture, with others in front of it that are not shown.
    pub fn decode(&mut self, host: &mut Host, packet: &[u8]) -> Result<Option<Coded>, String> {
        let mut shown = None;
        for frame in header::frames(packet)? {
            shown = self.frame(host, frame)?.or(shown);
        }
        Ok(shown.map(|f| Coded { frame: f, order: 0, first: true, restart_after: false, reorder: 0 }))
    }

    /// `None`: the frame is not to be shown. `Some(None)`: nobody looks at it.
    fn frame(&mut self, host: &mut Host, data: &[u8]) -> Result<Option<Option<MediaFrame>>, String> {
        let slots = &self.slots;
        let size = |i: usize| slots[i].as_ref().map(|r| (r.width, r.height));
        let h = match header::read(data, &mut self.kept, size)? {
            header::Frame::Again(i) => {
                let r = self.slots[i].as_ref().ok_or("a VP9 stream shows a picture that is not there")?;
                return Ok(Some(host.wanted.then(|| r.raster.frame(false, colour(r.format))).transpose()?));
            }
            header::Frame::Coded(h) => h,
        };
        if !self.started && h.kind == FrameKind::IntraOnly || h.kind == FrameKind::Key {
            self.started = true;
        }
        if !self.started {
            return Err("the stream does not start with a key frame".into());
        }
        match h.reset {
            Reset::All => self.saved = [DEFAULT; 4],
            Reset::Set(i) => self.saved[i] = DEFAULT,
            Reset::None => {}
        }
        let refs = self.references(&h)?;
        let kind = Kind {
            lossless: h.lossless(),
            intra: h.intra(),
            switchable_filter: h.filter == 4,
            high_precision: h.high_precision,
            both_sides: matches!(h.kind, FrameKind::Inter(r) if r[1].1 != r[0].1 || r[2].1 != r[0].1),
        };
        let mut used = self.saved[h.context].clone();
        let modes = probs::read(&data[h.len..h.len + h.compressed], kind, &mut used)?;

        let format = self.kept.format;
        let shape = Shape {
            width: h.width.next_multiple_of(8),
            height: h.height.next_multiple_of(8),
            depth: format.depth,
            motion: h.superblocks().0 as usize * h.superblocks().1 as usize * 1024,
        };
        seen(&h, &shape).check("VP9", SMALL, None)?;
        if self.frames.as_ref().is_none_or(|f| *f.shape() != shape) {
            host.check_size(&shape, "VP9", SMALL)?;
            self.frames = Some(Frames::new(shape));
        }
        let out = self.frames.as_mut().unwrap().take(host.mem())?;
        let win = Window { x: 0, y: 0, width: h.width, height: h.height };
        self.rasters.retain(|r| r.fits(win, format.depth) || Arc::strong_count(r) > 1);
        let free = self.rasters.iter().find(|r| Arc::strong_count(r) == 1 && r.fits(win, format.depth)).cloned();
        let raster = match free {
            Some(r) => r,
            None => {
                self.rasters.push(Arc::new(Raster::new(host.mem(), win, format.depth)?));
                Arc::clone(self.rasters.last().unwrap())
            }
        };

        let mut r = self.regs(&h, modes, &out, &refs)?;
        self.segment_maps(host, &h, &mut r)?;
        self.tables(host, &h, &data[h.len + h.compressed..], &used, &mut r)?;
        host.run_into(&mut r, &raster, Some(&out.packer(shape.height, false, [9, 10])?))?;

        if h.segmentation.enabled && h.segmentation.update_map {
            self.maps.as_mut().unwrap().second ^= true;
        }
        if h.save_probs {
            if h.adapt {
                let counts = read_counts(&host.tables(TABLE_BYTES)?.bytes()[COUNTS..COUNTS + COUNT_BYTES]);
                let after_key = self.last.as_ref().is_some_and(|l| l.key);
                used = probs::adapt(&self.saved[h.context], &used, &counts, modes, kind, after_key);
            }
            self.saved[h.context] = used;
        }
        let picture = Ref { frame: Arc::clone(&out), raster, width: h.width, height: h.height, format };
        for (_, slot) in self.slots.iter_mut().enumerate().filter(|(i, _)| h.refresh >> i & 1 == 1) {
            *slot = Some(picture.clone());
        }
        self.last = Some(Last {
            frame: out,
            size: (h.width, h.height),
            shown: h.show,
            key: h.kind == FrameKind::Key,
            inter: !h.intra(),
        });
        if !h.show {
            return Ok(None);
        }
        Ok(Some(host.wanted.then(|| picture.raster.frame(false, colour(format))).transpose()?))
    }

    /// The three references of an inter frame, checked against what the core can scale.
    // TODO(rusty-bends-overhaul): every reference has the frame's depth and at most twice its size, so
    // that the scale fits its register.
    fn references(&self, h: &Header) -> Result<Vec<Ref>, String> {
        let FrameKind::Inter(refs) = &h.kind else { return Ok(Vec::new()) };
        refs.iter()
            .map(|(i, _)| {
                let r = self.slots[*i].as_ref().ok_or("a VP9 frame refers to one that is not there")?;
                if r.format.depth != self.kept.format.depth {
                    return Err("a VP9 frame refers to one with other samples".into());
                }
                if r.width > 2 * h.width || r.height > 2 * h.height || h.width > 16 * r.width || h.height > 16 * r.height {
                    return Err(format!("a VP9 frame of {}x{} refers to one of {}x{}", h.width, h.height, r.width, r.height));
                }
                Ok(r.clone())
            })
            .collect()
    }

    fn regs(&self, h: &Header, m: Modes, out: &Frame, refs: &[Ref]) -> Result<Regs, String> {
        let mut r = Regs::new();
        regs::common(&mut r);
        r.set(regs::DEC_MODE, 13);
        r.flag(regs::L2_SHAPER, true);
        r.flag(regs::WRITE_MVS, !h.intra());
        r.flag(regs::FILTERING_DIS, h.level == 0);
        let (w, rows) = (h.width.div_ceil(8), h.height.div_ceil(8));
        r.set(regs::WIDTH_IN_CBS, w);
        r.set(regs::HEIGHT_IN_CBS, rows);
        r.word(20, 2 * w << 16 | 2 * rows);
        r.set(regs::MAX_CB_SIZE, 6);
        r.set(regs::MIN_CB_SIZE, 3);
        let depth = self.kept.format.depth;
        r.set(regs::DEPTH_Y, depth - 8);
        r.set(regs::DEPTH_C, depth - 8);
        r.flag(f::DEEP, depth > 8);
        r.flag(f::INTRA, h.intra());
        r.set(f::TX_MODE, m.tx);
        r.flag(f::LOSSLESS, h.lossless());
        for (field, v) in [f::Q_LUMA_DC, f::Q_CHROMA_DC, f::Q_CHROMA_AC].into_iter().zip(h.q_deltas) {
            r.set_signed(field, v);
        }
        r.set(f::LEVEL, h.level);
        r.set(f::SHARPNESS, h.sharpness);
        if h.deltas {
            let fields = [f::REF_DELTA_0, f::REF_DELTA_1, f::REF_DELTA_2, f::REF_DELTA_3, f::MODE_DELTA_0, f::MODE_DELTA_1];
            for (field, v) in fields.into_iter().zip(self.kept.ref_deltas.iter().chain(&self.kept.mode_deltas)) {
                r.set_signed(field, *v);
            }
        }
        r.flag(f::SEGMENTS, h.segmentation.enabled);
        r.flag(f::SEGMENT_UPDATE, h.segmentation.update_map);
        r.flag(f::SEGMENT_TEMPORAL, h.segmentation.temporal);
        for (i, word) in f::SEGMENT.into_iter().enumerate() {
            for (v, (at, width)) in segment(h, &self.kept, i).into_iter().zip([(0, 8), (8, 6), (15, 3), (14, 1)]) {
                r.set(Field(word as u16, at, width), v);
            }
        }
        r.set(regs::APF_THRESHOLD, 8);
        r.flag(regs::WR_4K_DIS, true);
        r.word(394, 0x0101_0000);
        r.set(regs::PP_IN_FORMAT, 1);
        out.as_output(&mut r)?;

        // A place without a reference points at the frame itself, so that a damaged stream cannot
        // send the core anywhere else.
        for (i, place) in PLACES.into_iter().enumerate() {
            refs.get(i).map_or(out, |p| &*p.frame).as_reference(&mut r, place)?;
        }
        let last = self.last.as_ref();
        let near = last.is_some_and(|l| l.shown && l.inter && l.size == (h.width, h.height)) && !h.resilient && !h.intra();
        r.flag(f::PREV_MVS, near);
        // The motion of the frame before this one, and behind it that of the last reference.
        last.filter(|_| near).map_or(out, |l| &*l.frame).motion_as_reference(&mut r, 0)?;
        refs.first().map_or(out, |p| &*p.frame).motion_as_reference(&mut r, 1)?;
        let FrameKind::Inter(places) = &h.kind else { return Ok(r) };
        r.set(f::FILTER_KIND, h.filter);
        r.flag(f::HIGH_PRECISION, h.high_precision);
        r.set(f::REFERENCE_MODE, m.reference);
        let side = places.map(|(_, s)| s);
        for (field, s) in [f::SIGN_LAST, f::SIGN_GOLDEN, f::SIGN_ALTREF].into_iter().zip(side) {
            r.flag(field, s);
        }
        // Of two references one is always the one on the other side (1 last, 2 golden, 3 alternative).
        let pair = match side {
            [l, g, _] if l == g => [3, 1, 2],
            [l, _, a] if l == a => [2, 1, 3],
            _ => [1, 2, 3],
        };
        for (field, v) in [f::COMP_FIXED, f::COMP_FIRST, f::COMP_SECOND].into_iter().zip(pair) {
            r.set(field, v);
        }
        for (i, p) in refs.iter().enumerate() {
            r.word(33 + i, p.width << 16 | p.height);
            r.word(36 + i, ((p.width << 14) / h.width) << 16 | (p.height << 14) / h.height);
            let (y, c) = p.frame.strides();
            r.word(42 + i, y << 16 | c);
        }
        Ok(r)
    }

    fn segment_maps(&mut self, host: &Host, h: &Header, r: &mut Regs) -> Result<(), String> {
        if self.maps.as_ref().is_none_or(|m| m.size != (h.width, h.height)) {
            self.maps = None;
            self.maps = Some(Maps::new(host, h)?);
        }
        let m = self.maps.as_mut().unwrap();
        if h.intra() || h.resilient {
            m.buf.bytes_mut().fill(0);
        }
        let (from, to) = if m.second { (m.one, 0) } else { (0, m.one) };
        r.addr(base::SEGMENTS_IN, m.buf.span(from, m.one)?);
        r.addr(base::SEGMENTS_OUT, m.buf.span(to, m.one)?);
        Ok(())
    }

    /// The compressed tiles, the probabilities, and the memory for filtering across tile columns.
    fn tables(&self, host: &mut Host, h: &Header, data: &[u8], p: &Probs, r: &mut Regs) -> Result<(), String> {
        let (data, cols, rows) = tiles(h, data)?;
        host.stream_room(data.len())?[..data.len()].copy_from_slice(&data);
        let stream = host.stream.as_ref().unwrap().span(0, data.len())?;
        r.word(regs::STREAM_LEN, stream.len() as u32);
        r.word(regs::STREAM_BUF_LEN, stream.len() as u32 + 1);
        r.addr(base::STREAM, stream);
        r.flag(f::TILES, cols.len() * rows.len() > 1);
        r.set(f::TILE_COLS, cols.len() as u32);
        r.set(f::TILE_ROWS, rows.len() as u32);
        let mem = host.tables(TABLE_BYTES)?;
        let bytes = mem.bytes_mut();
        bytes[..TABLE_BYTES].fill(0);
        write_probs(p, &h.segmentation, &mut bytes[..PROB_BYTES]);
        let sizes = rows.iter().flat_map(|h| cols.iter().map(move |w| [*w as u16, *h as u16]));
        if cols.len() * rows.len() * 4 > TILE_BYTES {
            return Err(format!("{}x{} tiles in a VP9 frame", cols.len(), rows.len()));
        }
        for (to, [w, h]) in bytes[TILES..].chunks_exact_mut(4).zip(sizes) {
            to[..2].copy_from_slice(&w.to_le_bytes());
            to[2..].copy_from_slice(&h.to_le_bytes());
        }
        r.addr(base::PROBS, mem.span(0, PROB_BYTES)?);
        r.addr(base::COUNTS, mem.span(COUNTS, COUNT_BYTES)?);
        r.addr(base::TILES, mem.span(TILES, TILE_BYTES)?);
        if cols.len() > 1 {
            let lines = h.height.next_multiple_of(64) as usize * (cols.len() - 1);
            let [filter, _, state] = host.edges(128 * lines)?;
            r.addr(base::TILE_EDGE_FILTER, filter);
            r.addr(base::TILE_EDGE_STATE, state);
        }
        Ok(())
    }
}

/// The frame as it is seen, without the samples that fill up its last blocks. The limit of the core
/// goes by this size, so frames of one coded size can lie on both sides of it.
// TODO(rusty-bends-overhaul): no frame with a side of `SMALL` pixels or less reaches the core.
fn seen(h: &Header, coded: &Shape) -> Shape {
    Shape { width: h.width, height: h.height, ..*coded }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_core_gets_every_probability_once() {
        // each probability a number of its own (as far as a byte goes), then all of them are there
        let mut to = vec![0u8; PROB_BYTES];
        let seg = Segmentation { tree: [1; 7], pred: [1; 3], ..Default::default() };
        let mut p = DEFAULT;
        p.coef.as_flattened_mut().as_flattened_mut().as_flattened_mut().as_flattened_mut().fill([1; 3]);
        write_probs(&p, &seg, &mut to);
        // 900 + 90 + 48 for key frames, 10 for segments, then the kinds in the order of `Probs`
        let kinds = 48 + 36 + 90 + 3 + 4 + 5 + 5 + 10 + 2 + 20 + 2 + 12 + 21 + 8 + 3 + 20 + 12 + 2 + 6 + 2;
        assert_eq!(to.iter().filter(|b| **b != 0).count(), 1038 + 10 + kinds + 3 * 576);
        assert_eq!(to[0x5a0..].iter().map(|b| usize::from(*b)).sum::<usize>(), 3 * 576);
    }

    #[test]
    fn counters_come_in_the_order_of_the_core() {
        let words: Vec<u8> = (0..COUNT_BYTES as u32 / 4).flat_map(u32::to_le_bytes).collect();
        let c = read_counts(&words);
        assert_eq!((c.y_mode[0][0], c.partition[0][0], c.is_inter[0][0], c.skip[0][0]), (42, 182, 258, 324));
        assert_eq!((c.tx[3][0][0], c.tx[2][0][0], c.tx[1][0][0], c.mv_joint[0], c.mv_hp[1][1]), (306, 314, 320, 330, 435));
        assert_eq!(c.token[0][0][0][0][0], [436, 437, 438]);
        let asked = 436 + 4 * 576;
        assert_eq!(c.more[0][0][0][0][1], [443, asked + 1 - 443]);
        assert_eq!(c.more[3][1][1][5][5][0] + c.more[3][1][1][5][5][1], (words.len() / 4) as u32 - 1);
    }

    fn header(extra: impl Fn(&mut Header)) -> Header {
        let mut h = Header {
            kind: FrameKind::Key,
            show: true,
            resilient: false,
            reset: Reset::All,
            refresh: 0xff,
            width: 640,
            height: 100,
            high_precision: false,
            filter: 0,
            save_probs: true,
            adapt: true,
            context: 0,
            level: 60,
            sharpness: 0,
            deltas: false,
            q: 100,
            q_deltas: [0; 3],
            segmentation: Segmentation::default(),
            tiles: (0, 0),
            len: 0,
            compressed: 1,
        };
        extra(&mut h);
        h
    }

    #[test]
    fn a_frame_whose_reference_is_missing_goes_nowhere() {
        let h = header(|h| h.kind = FrameKind::Inter([(0, false), (1, false), (2, false)]));
        assert!(Stream::new().references(&h).err().unwrap().contains("not there"));
    }

    #[test]
    fn tiles_without_blocks_are_left_out() {
        // 10x2 superblocks in 2x4 tiles: rows of 0, 1, 0 and 1 superblocks
        let h = header(|h| h.tiles = (1, 2));
        let mut data = Vec::new();
        for i in 1..8u8 {
            data.extend([0, 0, 0, i]);
            data.extend(vec![i; usize::from(i)]);
        }
        data.extend([9; 5]);
        let (out, cols, rows) = tiles(&h, &data).unwrap();
        assert_eq!((cols, rows), (vec![5, 5], vec![1, 1]));
        let want = [&[0, 0, 0, 3, 3, 3, 3, 0, 0, 0, 4, 4, 4, 4, 4, 0, 0, 0, 7][..], &[7; 7], &[9; 5]].concat();
        assert_eq!(out, want);
        for n in 0..data.len() - 4 {
            assert!(tiles(&h, &data[..n]).is_err(), "{n}");
        }
    }

    #[test]
    fn a_segment_changes_the_values_of_the_frame() {
        let mut kept = Kept::new();
        kept.segments[1].feature = [Some(-120), Some(9), Some(2), Some(0)];
        let on = header(|h| h.segmentation.enabled = true);
        assert_eq!(segment(&on, &kept, 0), [100, 60, 0, 0]);
        assert_eq!(segment(&on, &kept, 1), [0, 63, 3, 1]);
        kept.absolute = true;
        assert_eq!(segment(&on, &kept, 1), [0, 9, 3, 1]);
        assert_eq!(segment(&header(|_| ()), &kept, 1), [100, 60, 0, 0]);
    }

    #[test]
    fn a_frame_too_small_for_the_core_is_refused_by_its_real_size() {
        let ask = |width: u32, height: u32| {
            let h = header(|h| (h.width, h.height) = (width, height));
            let coded = Shape { width: width.next_multiple_of(8), height: height.next_multiple_of(8), depth: 8, motion: 0 };
            seen(&h, &coded).check("VP9", SMALL, None)
        };
        for n in 1..=75 {
            assert!(ask(n, 200).unwrap_err().contains(&format!("{n}x200")), "{n}");
            assert!(ask(200, n).is_err(), "{n}");
        }
        for n in [76, 78, 80, 1080] {
            assert_eq!(ask(n, 200), Ok(()));
            assert_eq!(ask(200, n), Ok(()));
        }
    }
}
