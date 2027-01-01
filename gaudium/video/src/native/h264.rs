//! H.264 on a decoder core. The core parses slices itself; this side reads the parameter sets and
//! the start of each slice header, works out picture order and reference marking (ITU-T H.264,
//! clause 8.2), and gives the core the reference frames and their initial order.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::bits::{marked_damaged, payload, refuse_marked, units, Bits};
use super::h264_tables::CABAC;
use super::jpeg::{swap_words, ZIGZAG_8X8};
use super::mem::{DmaBuf, Span};
use super::picture::{Frame, Frames, Shape, Window};
use super::regs::{self, base, h264 as f, Regs};
use super::{Coded, Host, Look};
use crate::mp4::Mp4VideoTrack;
use crate::soft::h264_reader::{self, Rules, Start, ZIGZAG_4X4};
use crate::soft::h264_vectors::{Lists, Taken};
use crate::Colour;

/// Context start values, picture order of 16 references and the current picture, scaling matrices.
const TABLE_BYTES: usize = 3680 + 36 * 4 + 6 * 16 + 2 * 64;
const SLOTS: usize = 16;
/// Bytes of a slice header that are looked at.
const HEADER: usize = 1024;

/// Default scaling matrices in scan order (table 7-2 to 7-4), intra then inter.
const DEFAULT_4X4: [[u8; 16]; 2] = [
    [6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42],
    [10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34],
];
const DEFAULT_8X8: [[u8; 64]; 2] = [
    [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25,
        27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31, 31, 33, 33, 33, 33, 33, 36, 36,
        36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22,
        24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 30, 30,
        30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Scaling {
    pub small: [[u8; 16]; 6],
    pub large: [[u8; 64]; 2],
}

impl Scaling {
    pub const FLAT: Self = Self { small: [[16; 16]; 6], large: [[16; 64]; 2] };

    fn defaults() -> Self {
        let s = DEFAULT_4X4;
        Self { small: [s[0], s[0], s[0], s[1], s[1], s[1]], large: DEFAULT_8X8 }
    }

    /// Reads the lists of a parameter set. `fall_back` stands in for a list that is not sent.
    fn read(b: &mut Bits, large: usize, fall_back: &Self) -> Result<Self, String> {
        fn list<const N: usize>(b: &mut Bits, default: &[u8; N]) -> Result<[u8; N], String> {
            let (mut last, mut next) = (8i32, 8i32);
            let mut out = [0; N];
            for (i, o) in out.iter_mut().enumerate() {
                if next != 0 {
                    next = (last + b.se_in(-128, 127, "scaling step")? + 256) % 256;
                    if i == 0 && next == 0 {
                        return Ok(*default);
                    }
                }
                if next != 0 {
                    last = next;
                }
                *o = last as u8;
            }
            Ok(out)
        }
        let mut s = fall_back.clone();
        for i in 0..6 {
            if b.flag()? {
                s.small[i] = list(b, &DEFAULT_4X4[i / 3])?;
            } else if i % 3 != 0 {
                s.small[i] = s.small[i - 1];
            }
        }
        for i in 0..large {
            if b.flag()? {
                let l = list(b, &DEFAULT_8X8[i % 2])?;
                if i < 2 {
                    s.large[i] = l;
                }
            }
        }
        Ok(s)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sps {
    baseline: bool,
    pub depth: u32,
    pub grey: bool,
    pub frame_num_len: u32,
    poc_type: u32,
    poc_lsb_len: u32,
    delta_always_zero: bool,
    offset_non_ref: i32,
    offset_bottom: i32,
    offset_ref: Vec<i32>,
    max_refs: usize,
    pub width_mbs: u32,
    pub height_mbs: u32,
    pub direct_8x8: bool,
    crop: [u32; 4],
    pub scaling: Option<Scaling>,
    /// How many decoded pictures can wait for one that is shown earlier.
    pub reorder: usize,
    pub colour: Colour,
}

/// Decoded picture buffer size of a level in macroblocks (table A-1).
fn level_dpb_mbs(level: u32, constraint3: bool, profile: u32) -> u32 {
    match level {
        11 if constraint3 && matches!(profile, 66 | 77 | 88) => 396,
        0..=10 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110_400,
        51 | 52 => 184_320,
        _ => 696_320,
    }
}

impl Sps {
    fn read(b: &mut Bits) -> Result<(usize, Self), String> {
        let profile = b.u(8)?;
        let constraints = b.u(8)?;
        let level = b.u(8)?;
        let id = b.ue_max(31, "SPS number")? as usize;
        let (mut depth, mut grey, mut scaling) = (8, false, None);
        if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
            let chroma = b.ue_max(3, "chroma format")?;
            if chroma > 1 {
                return Err("H.264 with 4:2:2 or 4:4:4 chroma".into());
            }
            grey = chroma == 0;
            depth = 8 + b.ue_max(6, "bit depth")?;
            if 8 + b.ue_max(6, "bit depth")? != depth || ![8, 10].contains(&depth) {
                return Err("H.264 with 9 or more than 10 bits, or with unequal depths".into());
            }
            if b.flag()? {
                return Err("H.264 with lossless transform bypass".into());
            }
            if b.flag()? {
                scaling = Some(Scaling::read(b, 2, &Scaling::defaults())?);
            }
        }
        let frame_num_len = 4 + b.ue_max(12, "frame number length")?;
        let poc_type = b.ue_max(2, "picture order type")?;
        let (mut poc_lsb_len, mut delta_always_zero) = (0, false);
        let (mut offset_non_ref, mut offset_bottom, mut offset_ref) = (0, 0, Vec::new());
        if poc_type == 0 {
            poc_lsb_len = 4 + b.ue_max(12, "picture order length")?;
        } else if poc_type == 1 {
            delta_always_zero = b.flag()?;
            offset_non_ref = b.se()?;
            offset_bottom = b.se()?;
            for _ in 0..b.ue_max(255, "picture order cycle")? {
                offset_ref.push(b.se()?);
            }
        }
        let max_refs = b.ue_max(16, "reference frames")? as usize;
        b.flag()?; // whether frame numbers may be left out: the processor fills those in any case, a core gets none
        let width_mbs = 1 + b.ue_max(255, "width")?;
        let height_mbs = 1 + b.ue_max(255, "height")?;
        if !b.flag()? {
            return Err("interlaced H.264".into());
        }
        let direct_8x8 = b.flag()?;
        let mut crop = [0; 4];
        if b.flag()? {
            for c in &mut crop {
                *c = b.ue_max(2047, "crop")?;
            }
        }
        let dpb = (level_dpb_mbs(level, constraints & 0x10 != 0, profile) / (width_mbs * height_mbs)).min(16) as usize;
        let mut reorder = dpb.max(max_refs);
        let mut colour = Colour::VIDEO;
        if b.flag()? {
            // A damaged usability block costs only the shorter delay.
            colour = b.video_signal().unwrap_or(colour);
            if let Ok(Some(n)) = Self::vui_reorder(b) {
                reorder = n;
            }
        }
        if poc_type == 2 {
            reorder = 0;
        }
        let sps = Self {
            baseline: profile == 66,
            depth,
            grey,
            frame_num_len,
            poc_type,
            poc_lsb_len,
            delta_always_zero,
            offset_non_ref,
            offset_bottom,
            offset_ref,
            max_refs,
            width_mbs,
            height_mbs,
            direct_8x8,
            crop,
            scaling,
            reorder,
            colour,
        };
        sps.window()?;
        Ok((id, sps))
    }

    fn vui_reorder(b: &mut Bits) -> Result<Option<usize>, String> {
        if b.flag()? {
            b.ue()?;
            b.ue()?;
        }
        if b.flag()? {
            b.skip(65)?;
        }
        let mut hrd = false;
        for _ in 0..2 {
            if b.flag()? {
                hrd = true;
                let n = 1 + b.ue_max(31, "HRD entries")?;
                b.skip(8)?;
                for _ in 0..n {
                    b.ue()?;
                    b.ue()?;
                    b.skip(1)?;
                }
                b.skip(20)?;
            }
        }
        b.skip(1 + u32::from(hrd))?;
        if !b.flag()? {
            return Ok(None);
        }
        b.skip(1)?;
        for _ in 0..4 {
            b.ue()?;
        }
        Ok(Some(b.ue_max(16, "reordered frames")? as usize))
    }

    pub fn window(&self) -> Result<Window, String> {
        let (w, h) = (16 * self.width_mbs, 16 * self.height_mbs);
        let [l, r, t, b] = self.crop.map(|c| c * if self.grey { 1 } else { 2 });
        if l + r + 2 > w || t + b + 2 > h {
            return Err("crop leaves no picture".into());
        }
        // The output unit starts at even positions.
        Ok(Window { x: l & !1, y: t & !1, width: w - r - (l & !1), height: h - b - (t & !1) })
    }

    pub fn shape(&self) -> Shape {
        let motion = self.width_mbs as usize * self.height_mbs as usize * 80;
        Shape { width: 16 * self.width_mbs, height: 16 * self.height_mbs, depth: self.depth, motion }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Pps {
    pub sps: usize,
    pub cabac: bool,
    order_present: bool,
    refs: [u32; 2],
    weight_pred: bool,
    pub weight_bipred: u32,
    init_qp: i32,
    pub chroma_qp: [i32; 2],
    filter_control: bool,
    pub const_intra: bool,
    redundant: bool,
    pub transform_8x8: bool,
    pub scaling: Option<Scaling>,
}

impl Pps {
    fn read(b: &mut Bits, all: &[Option<Sps>]) -> Result<(usize, Self), String> {
        let id = b.ue_max(255, "PPS number")? as usize;
        let sps = b.ue_max(31, "SPS number")? as usize;
        let cabac = b.flag()?;
        let order_present = b.flag()?;
        if b.ue()? != 0 {
            return Err("H.264 with slice groups".into());
        }
        let refs = [1 + b.ue_max(31, "references")?, 1 + b.ue_max(31, "references")?];
        let weight_pred = b.flag()?;
        let weight_bipred = b.u(2)?;
        let init_qp = 26 + b.se_in(-38, 25, "start QP")?;
        b.se()?;
        let offset = b.se_in(-12, 12, "chroma QP offset")?;
        let mut p = Self {
            sps,
            cabac,
            order_present,
            refs,
            weight_pred,
            weight_bipred,
            init_qp,
            chroma_qp: [offset; 2],
            filter_control: b.flag()?,
            const_intra: b.flag()?,
            redundant: b.flag()?,
            transform_8x8: false,
            scaling: None,
        };
        if b.more_data() {
            p.transform_8x8 = b.flag()?;
            if b.flag()? {
                let of_sps = all[sps].as_ref().and_then(|s| s.scaling.clone()).unwrap_or_else(Scaling::defaults);
                p.scaling = Some(Scaling::read(b, if p.transform_8x8 { 2 } else { 0 }, &of_sps)?);
            }
            p.chroma_qp[1] = b.se_in(-12, 12, "chroma QP offset")?;
        }
        Ok((id, p))
    }
}

/// Whether a unit is a picture parameter set for CABAC, also one that is [`marked_damaged`].
fn chooses_cabac(unit: &[u8]) -> Result<bool, String> {
    if unit.first().is_none_or(|b| b & 31 != 8) {
        return Ok(false);
    }
    let mut b = Bits::new(&unit[1..], HEADER);
    (b.ue()?, b.ue()?);
    b.flag()
}

/// Whether a file's video is one that a core takes: no unit that is [`marked_damaged`], no CABAC in any
/// parameter set, no picture that is too small, and none that is missing or names one that is.
// TODO(proof #1217): false for every track of which `refuse_cabac` or `refuse_marked` refuses a packet.
pub fn for_card(track: &Mp4VideoTrack, file: &[u8]) -> bool {
    let fits = |u: &[u8]| match u.first().map(|b| b & 31) {
        _ if marked_damaged(u) => false,
        Some(7) => Sps::read(&mut Bits::new(&u[1..], HEADER)).is_ok_and(|(_, s)| s.shape().check("H.264", SMALL, None).is_ok()),
        Some(8) => chooses_cabac(u) == Ok(false),
        _ => true,
    };
    track.params.sps.iter().chain(&track.params.pps).all(|u| fits(u))
        && (0..track.samples.len()).all(|i| track.units(i, file).is_ok_and(|mut units| units.all(|u| u.is_ok_and(fits))))
        && follows(track, file).is_ok()
}

/// Reads the slice headers of a whole file, and refuses it for what [`check`] would refuse later, when
/// the processor can no longer take the file instead.
// TODO(proof #1217): a core gets no file of which a slice names a picture that is missing.
fn follows(track: &Mp4VideoTrack, file: &[u8]) -> Result<(), String> {
    let (mut sets, mut dpb) = (Sets::new(), Dpb::new());
    let mut started = false;
    sets.take(track.params.sps.iter().chain(&track.params.pps).map(Vec::as_slice))?;
    for i in 0..track.samples.len() {
        let units = track.units(i, file).and_then(Iterator::collect::<Result<Vec<_>, _>>).map_err(|e| e.to_string())?;
        let Some((h, slices)) = sets.take(units.into_iter().filter(|u| !u.is_empty()))? else { continue };
        started |= h.idr;
        if !started {
            return Err("the stream does not start with a key frame".into());
        }
        let sps = sets.of(&h)?;
        let poc = dpb.start(sps, &h)?;
        dpb.taken = check_slices(&slices, &sets, &dpb, &h, poc[0].min(poc[1]), CHECK_LIMIT)?;
        dpb.finish(sps, &h, poc, ());
    }
    Ok(())
}

/// Refuses a packet with a picture parameter set for CABAC, whoever would decode it. Damaged CABAC
/// data can send a core to context memory that nothing has written since the card was reset; the
/// driver answers that memory error with a reset of the whole card.
// TODO(proof #1217): no slice of a stream with a CABAC parameter set is given to a core.
fn refuse_cabac(packet: &[u8]) -> Result<(), String> {
    for u in units(packet) {
        if chooses_cabac(u)? {
            return Err("H.264 with CABAC coding is refused, because a damaged file of this kind can reset the card; \
                        send the video as HEVC or as single pictures"
                .into());
        }
    }
    Ok(())
}

/// Reference marking commands of a slice (clause 7.3.3.3).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Marking {
    long_idr: bool,
    adaptive: Option<Vec<(u32, u32, u32)>>,
}

/// Explicit weights (clause 7.3.3.2); each is a weight and an offset, for luma, Cb and Cr.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Weights {
    /// The scale of the luma and of the chroma weights, as a power of two.
    pub log: [u32; 2],
    pub of: [Vec<[[i32; 2]; 3]>; 2],
}

/// What a slice says about the filter at the edges of its blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Filter {
    /// 0 for all edges, 1 for none, 2 for all but those to other slices.
    pub off: u32,
    pub offsets: [i32; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct Slice {
    pub pps: usize,
    pub idr: bool,
    pub reference: bool,
    pub first_mb: u32,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc_lsb: i32,
    pub delta_poc: [i32; 2],
    pub redundant: bool,
    pub marking: Marking,
    order_bits: u32,
    marking_bits: u32,
    /// What the slice data depends on, and where it starts.
    pub start: Start,
    /// How the two lists of references differ from their first order.
    pub changes: [Vec<(u32, u32)>; 2],
    /// Weights that are sent, for each list and reference: luma, Cb, Cr with weight and offset.
    pub weights: Option<Weights>,
    /// For B: vectors come from the neighbours, not from another picture.
    pub spatial: bool,
    pub filter: Filter,
}

impl Slice {
    pub fn read(unit: &[u8], sps: &[Option<Sps>], pps: &[Option<Pps>]) -> Result<Self, String> {
        let (kind, ref_idc) = (unit[0] & 31, unit[0] >> 5 & 3);
        let b = &mut Bits::new(&unit[1..], HEADER);
        let first_mb = b.ue()?;
        let slice_type = b.ue_max(9, "slice type")? % 5;
        let id = b.ue_max(255, "PPS number")? as usize;
        let p = pps[id].as_ref().ok_or("slice names a missing PPS")?;
        let s = sps[p.sps].as_ref().ok_or("slice names a missing SPS")?;
        if slice_type > 2 {
            return Err("H.264 switching slices".into());
        }
        let frame_num = b.u(s.frame_num_len)?;
        let idr = kind == 5;
        let idr_pic_id = if idr { b.ue_max(65535, "IDR number")? } else { 0 };
        let at = b.pos();
        let (mut poc_lsb, mut delta_poc) = (0, [0; 2]);
        if s.poc_type == 0 {
            poc_lsb = b.u(s.poc_lsb_len)? as i32;
            if p.order_present {
                delta_poc[0] = b.se()?;
            }
        } else if s.poc_type == 1 && !s.delta_always_zero {
            delta_poc[0] = b.se()?;
            if p.order_present {
                delta_poc[1] = b.se()?;
            }
        }
        let order_bits = (b.pos() - at) as u32;
        let redundant = p.redundant && b.ue()? != 0;
        let is_b = slice_type == 1;
        let spatial = is_b && b.flag()?;
        let mut refs = p.refs;
        if slice_type < 2 && b.flag()? {
            refs[0] = 1 + b.ue_max(15, "references")?;
            if is_b {
                refs[1] = 1 + b.ue_max(15, "references")?;
            }
        }
        let lists = [slice_type < 2, is_b];
        let last_num = (1 << s.frame_num_len) - 1;
        let mut changes = [Vec::new(), Vec::new()];
        for ((_, n), changes) in lists.iter().zip(refs).zip(&mut changes).filter(|((&l, _), _)| l) {
            if b.flag()? {
                loop {
                    let v = match b.ue_max(3, "list change")? {
                        3 => break,
                        2 => (2, b.ue_max(15, "long-term picture")?),
                        way => (way, b.ue_max(last_num, "picture difference")?),
                    };
                    changes.push(v);
                    if changes.len() > n as usize {
                        return Err("more list changes than references".into());
                    }
                }
            }
        }
        let mut weights = None;
        if p.weight_pred && slice_type == 0 || p.weight_bipred == 1 && is_b {
            let mut w = Weights { log: [b.ue_max(7, "weight scale")?, 0], of: [Vec::new(), Vec::new()] };
            if !s.grey {
                w.log[1] = b.ue_max(7, "weight scale")?;
            }
            let pair = |b: &mut Bits| Ok::<_, String>([b.se_in(-128, 127, "weight")?, b.se_in(-128, 127, "weight")?]);
            for ((_, n), of) in lists.iter().zip(refs).zip(&mut w.of).filter(|((&l, _), _)| l) {
                for _ in 0..n {
                    let mut one = [[1 << w.log[0], 0], [1 << w.log[1], 0], [1 << w.log[1], 0]];
                    if b.flag()? {
                        one[0] = pair(b)?;
                    }
                    if !s.grey && b.flag()? {
                        (one[1], one[2]) = (pair(b)?, pair(b)?);
                    }
                    of.push(one);
                }
            }
            weights = Some(w);
        }
        let at = b.pos();
        let mut marking = Marking::default();
        if ref_idc != 0 {
            if idr {
                b.flag()?;
                marking.long_idr = b.flag()?;
            } else if b.flag()? {
                let mut ops = Vec::new();
                loop {
                    let op = b.ue_max(6, "marking command")?;
                    if op == 0 {
                        break;
                    }
                    let x = match op {
                        1 | 3 => b.ue_max(last_num, "picture difference")?,
                        4 => b.ue_max(16, "long-term pictures")?,
                        5 => 0,
                        _ => b.ue_max(15, "long-term picture")?,
                    };
                    let y = if op == 3 { b.ue_max(15, "long-term picture")? } else { 0 };
                    ops.push((op, x, y));
                    if ops.len() > 66 {
                        return Err("too many marking commands".into());
                    }
                }
                marking.adaptive = Some(ops);
            }
        }
        let marking_bits = (b.pos() - at) as u32;
        let init = if p.cabac && slice_type != 2 { 1 + b.ue_max(2, "context table")? as usize } else { 0 };
        let qp = p.init_qp + b.se_in(-87, 87, "slice QP")?;
        if !(-6 * (s.depth as i32 - 8)..=51).contains(&qp) {
            return Err(format!("slice QP {qp}"));
        }
        let mut filter = Filter::default();
        if p.filter_control {
            filter.off = b.ue_max(2, "filter control")?;
            if filter.off != 1 {
                filter.offsets = [2 * b.se_in(-6, 6, "filter offset")?, 2 * b.se_in(-6, 6, "filter offset")?];
            }
        }
        if lists.iter().zip(refs).any(|(&l, n)| l && n > 16) {
            return Err("more than 16 references".into());
        }
        while p.cabac && b.pos() % 8 != 0 {
            if !b.flag()? {
                return Err("damaged H.264: bits before the slice data".into());
            }
        }
        let start = Start { kind: slice_type, refs, init, qp, first_mb: first_mb as usize, bit: b.pos() };
        Ok(Self {
            pps: id,
            idr,
            reference: ref_idc != 0,
            first_mb,
            frame_num,
            idr_pic_id,
            poc_lsb,
            delta_poc,
            redundant,
            marking,
            order_bits,
            marking_bits,
            start,
            changes,
            weights,
            spatial,
            filter,
        })
    }
}

/// Longest time for one picture. A 4K picture of 7 MB takes half a second.
const CHECK_LIMIT: Duration = Duration::from_secs(5);
/// More than the most data of a macroblock with 10-bit samples (3968 bits, clause A.3.1).
const MB_BYTES: usize = 512;

pub(crate) fn rules(s: &Sps, p: &Pps, until: Instant) -> Rules {
    Rules {
        width_mbs: s.width_mbs as usize,
        height_mbs: s.height_mbs as usize,
        depth: s.depth,
        grey: s.grey,
        direct_8x8: s.direct_8x8,
        transform_8x8: p.transform_8x8,
        const_intra: p.const_intra,
        cabac: p.cabac,
        until,
    }
}

/// Looks at every slice of a picture before a core gets it. The slices must agree on what the core is
/// told once for the whole picture, and the references that they name must be there. The slices of
/// a stream with CABAC are also read to their end (see [`h264_reader`]), and so are the references of
/// each macroblock. Returns the pictures that they take from, which stays empty for other streams.
// TODO(proof #1217): a core never gets a slice that names a missing reference, or one of a
// stream with CABAC that this did not read to its end or that takes from a picture not there.
fn check<F: Clone>(sent: &[u8], sets: &Sets, dpb: &Dpb<F>, first: &Slice, order: i32, limit: Duration) -> Result<Taken, String> {
    let p = sets.pps[first.pps].as_ref().ok_or("missing PPS")?;
    let s = sets.sps[p.sps].as_ref().ok_or("missing SPS")?;
    if sets.cabac && sent.len() > MB_BYTES * (s.width_mbs * s.height_mbs) as usize + 4096 {
        return Err("damaged H.264: more data than a picture can have".into());
    }
    let units = units(sent);
    // Nothing goes to the core that is not part of a unit read below.
    if units.iter().map(|u| 4 + u.len()).sum::<usize>() != sent.len() {
        return Err("damaged H.264: bytes outside of a slice".into());
    }
    check_slices(&units, sets, dpb, first, order, limit)
}

/// [`check`] for the slices of a picture as units.
fn check_slices<F: Clone>(units: &[&[u8]], Sets { sps, pps, cabac }: &Sets, dpb: &Dpb<F>, first: &Slice, order: i32, limit: Duration) -> Result<Taken, String> {
    let p = pps[first.pps].as_ref().ok_or("missing PPS")?;
    let s = sps[p.sps].as_ref().ok_or("missing SPS")?;
    let rules = rules(s, p, Instant::now() + limit);
    let all = rules.width_mbs * rules.height_mbs;
    dpb.check_marking(s, first, order)?;
    let mut taken = if *cabac { Taken::new(rules.width_mbs, rules.height_mbs) } else { Taken::default() };
    let mut next = 0;
    for u in units {
        let h = Slice::read(u, sps, pps)?;
        let same = |h: &Slice| (h.pps, h.idr, h.reference, h.frame_num, h.idr_pic_id, h.poc_lsb, h.delta_poc, h.order_bits, h.marking_bits);
        if same(&h) != same(first) || h.redundant || h.marking != first.marking {
            return Err("damaged H.264: the slices of a picture do not agree".into());
        }
        dpb.check_references(s, &h, order)?;
        let at = h.start.first_mb;
        if !*cabac {
            // (without its data nobody knows where the slice before ends)
            if at < next || next == 0 && at > 0 || at >= all {
                return Err("damaged H.264: a slice is missing or out of order".into());
            }
            next = at + 1;
            continue;
        }
        if at != next {
            return Err("damaged H.264: a slice is missing".into());
        }
        let lists = dpb.taken_from(s, &h, order);
        next = h264_reader::slice(&payload(&u[1..])?, &rules, &h.start, |at, mb| Ok(taken.add(&lists, at, mb)?))?;
    }
    if *cabac && next != all {
        return Err("damaged H.264: the picture is not complete".into());
    }
    Ok(taken)
}

const MISSING: &str = "a picture that is needed for a later one is missing";

/// A picture kept for reference. `F` is the frame memory; tests use a number.
#[derive(Clone, Debug)]
pub(crate) struct Ref<F> {
    pub frame: F,
    pub frame_num: u32,
    pub long: Option<u32>,
    pub poc: [i32; 2],
    /// Counts the pictures from 1.
    id: u32,
    /// The pictures that it takes from, by `id`, if [`check`] looked.
    taken: Arc<Taken>,
}

/// The reference pictures, each in a fixed slot until it is dropped, and the counters that picture
/// order and gaps depend on.
#[derive(Debug)]
pub(crate) struct Dpb<F> {
    pub slots: [Option<Ref<F>>; SLOTS],
    prev_ref_frame_num: u32,
    prev_frame_num: u32,
    prev_offset: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_reset: bool,
    pictures: u32,
    /// What [`check`] says about the picture that [`Self::finish`] gets next.
    taken: Taken,
}

impl<F: Clone> Dpb<F> {
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            prev_ref_frame_num: 0,
            prev_frame_num: 0,
            prev_offset: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_reset: false,
            pictures: 0,
            taken: Taken::default(),
        }
    }

    pub fn live(&self) -> impl Iterator<Item = (usize, &Ref<F>)> {
        self.slots.iter().enumerate().filter_map(|(i, r)| r.as_ref().map(|r| (i, r)))
    }

    /// Top and bottom picture order of the current picture (clause 8.2.1).
    pub fn order(&mut self, s: &Sps, h: &Slice) -> [i32; 2] {
        let max_frame_num = 1i32 << s.frame_num_len;
        if s.poc_type == 0 {
            if h.idr {
                (self.prev_poc_msb, self.prev_poc_lsb) = (0, 0);
            }
            let max = 1i32 << s.poc_lsb_len;
            let (lsb, prev) = (h.poc_lsb, self.prev_poc_lsb);
            let msb = if lsb < prev && prev - lsb >= max / 2 {
                self.prev_poc_msb.wrapping_add(max)
            } else if lsb > prev && lsb - prev > max / 2 {
                self.prev_poc_msb.wrapping_sub(max)
            } else {
                self.prev_poc_msb
            };
            let top = msb.wrapping_add(lsb);
            if h.reference {
                (self.prev_poc_msb, self.prev_poc_lsb) = (msb, lsb);
            }
            return [top, top.wrapping_add(h.delta_poc[0])];
        }
        let before = if self.prev_reset { 0 } else { self.prev_offset };
        let offset = if h.idr {
            0
        } else if self.prev_frame_num > h.frame_num {
            before.wrapping_add(max_frame_num)
        } else {
            before
        };
        self.prev_offset = offset;
        let n = offset.wrapping_add(h.frame_num as i32);
        if s.poc_type == 2 {
            let t = if h.idr { 0 } else { n.wrapping_mul(2) - i32::from(!h.reference) };
            return [t, t];
        }
        let cycle = s.offset_ref.len() as i32;
        let mut abs = if cycle != 0 { n } else { 0 };
        if !h.reference && abs > 0 {
            abs -= 1;
        }
        let mut poc = 0i32;
        if abs > 0 {
            let all = s.offset_ref.iter().fold(0i32, |a, &o| a.wrapping_add(o));
            poc = all.wrapping_mul((abs - 1) / cycle);
            for o in &s.offset_ref[..=((abs - 1) % cycle) as usize] {
                poc = poc.wrapping_add(*o);
            }
        }
        if !h.reference {
            poc = poc.wrapping_add(s.offset_non_ref);
        }
        let top = poc.wrapping_add(h.delta_poc[0]);
        [top, top.wrapping_add(s.offset_bottom).wrapping_add(h.delta_poc[1])]
    }

    pub fn pic_num(r: &Ref<F>, current: u32, max: i32) -> i32 {
        let n = r.frame_num as i32;
        if r.frame_num > current { n - max } else { n }
    }

    /// Drops the oldest short-term reference when `keep` pictures are held (clause 8.2.5.3).
    fn slide(&mut self, keep: usize, current: u32, max: i32) {
        while self.live().count() >= keep.max(1) {
            let oldest = self.live().filter(|(_, r)| r.long.is_none()).min_by_key(|(_, r)| Self::pic_num(r, current, max));
            // Only long-term pictures left: the stream is damaged, take the first one.
            let Some(i) = oldest.or_else(|| self.live().next()).map(|(i, _)| i) else { return };
            self.slots[i] = None;
        }
    }

    // TODO(proof #1217): at most `SLOTS` pictures are held, and each keeps its slot.
    fn put(&mut self, r: Ref<F>) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.is_none()) {
            *s = Some(r);
        }
    }

    /// Fills frame numbers that the stream skipped with copies of the last reference.
    pub fn fill_gap(&mut self, s: &Sps, h: &Slice) {
        let max = 1u32 << s.frame_num_len;
        if h.idr || h.frame_num == self.prev_ref_frame_num {
            return;
        }
        let missing = (h.frame_num + max - self.prev_ref_frame_num - 1) % max;
        let last = self.prev_ref_frame_num;
        let Some(copy) = self.live().filter(|(_, r)| r.long.is_none()).max_by_key(|(_, r)| Self::pic_num(r, last, max as i32)).map(|(_, r)| r.clone()) else {
            return;
        };
        for k in (0..missing.min(s.max_refs as u32)).rev() {
            let n = (h.frame_num + max - 1 - k) % max;
            self.slide(s.max_refs, n, max as i32);
            self.put(Ref { frame_num: n, ..copy.clone() });
            (self.prev_ref_frame_num, self.prev_frame_num) = (n, n);
        }
    }

    /// What comes before a picture for a core: a key frame drops all others, and no frame number may be
    /// missing or come twice (clause 7.4.3), not even where the stream says that it leaves some out:
    /// the pictures that [`Self::fill_gap`] makes up are no references. Returns its order.
    fn start(&mut self, s: &Sps, h: &Slice) -> Result<[i32; 2], String> {
        if h.idr {
            *self = Self::new();
        }
        let next = (self.prev_ref_frame_num + 1) % (1 << s.frame_num_len);
        if if h.idr { h.frame_num != 0 || !h.reference } else { h.frame_num != next } {
            return Err("damaged H.264: a picture is missing or comes twice".into());
        }
        Ok(self.order(s, h))
    }

    /// Initial order of the references for P slices, and for list 0 and 1 of B slices
    /// (clause 8.2.4.2), as slot numbers.
    pub fn lists(&self, frame_num: u32, poc: i32, max: i32) -> [Vec<usize>; 3] {
        let mut short: Vec<_> = self.live().filter(|(_, r)| r.long.is_none()).collect();
        let mut long: Vec<_> = self.live().filter(|(_, r)| r.long.is_some()).collect();
        long.sort_by_key(|(_, r)| r.long);
        let order = |r: &Ref<F>| r.poc[0].min(r.poc[1]);
        short.sort_by_key(|(_, r)| -Self::pic_num(r, frame_num, max));
        let p: Vec<usize> = short.iter().chain(&long).map(|e| e.0).collect();
        short.sort_by_key(|(_, r)| order(r));
        let (before, after): (Vec<_>, Vec<_>) = short.into_iter().partition(|(_, r)| order(r) < poc);
        let before: Vec<usize> = before.iter().rev().map(|e| e.0).collect();
        let after: Vec<usize> = after.iter().map(|e| e.0).collect();
        let long: Vec<usize> = long.iter().map(|e| e.0).collect();
        let l0 = [&before[..], &after, &long].concat();
        let mut l1 = [&after[..], &before, &long].concat();
        if l1.len() > 1 && l0 == l1 {
            l1.swap(0, 1);
        }
        [p, l0, l1]
    }

    /// The picture that a change of a list names (clause 8.2.4.3), as its slot. `likely` is the number
    /// that the next change counts from.
    fn changed(&self, h: &Slice, max: i32, likely: &mut i32, (way, v): (u32, u32)) -> Option<usize> {
        let found = if way == 2 {
            self.live().find(|(_, r)| r.long == Some(v))
        } else {
            let (step, now) = (v as i32 + 1, h.frame_num as i32);
            *likely = (*likely + if way == 0 { max - step } else { step }) % max;
            let number = if *likely > now { *likely - max } else { *likely };
            self.live().find(|(_, r)| r.long.is_none() && Self::pic_num(r, h.frame_num, max) == number)
        };
        found.map(|(slot, _)| slot)
    }

    /// The references of a slice (clause 8.2.4) as slots of the buffer, one for each number it can name.
    pub fn named(&self, s: &Sps, h: &Slice, order: i32) -> [Vec<Option<usize>>; 2] {
        let max = 1i32 << s.frame_num_len;
        let [p, b0, b1] = self.lists(h.frame_num, order, max);
        let first = match h.start.kind {
            0 => [p, Vec::new()],
            1 => [b0, b1],
            _ => return [Vec::new(), Vec::new()],
        };
        let mut out = first.map(|l| l.into_iter().map(Some).collect::<Vec<_>>());
        for (l, list) in out.iter_mut().enumerate() {
            let count = if l == 1 && h.start.kind == 0 { 0 } else { h.start.refs[l] as usize };
            list.resize(count, None);
            let mut likely = h.frame_num as i32;
            for (i, &(way, v)) in h.changes[l].iter().enumerate() {
                let found = self.changed(h, max, &mut likely, (way, v));
                // It goes to place `i`; the others move back, and its old place closes.
                list.insert(i, found);
                if let Some(again) = (i + 1..list.len()).find(|&k| found.is_some() && list[k] == found) {
                    list.remove(again);
                }
                list.truncate(count);
            }
        }
        out
    }

    /// Refuses a slice of which a list is empty or has a place without a picture, or which changes a list
    /// with one that is not there.
    // TODO(proof #1217): every number that a slice may use names a picture that was sent.
    fn check_references(&self, s: &Sps, h: &Slice, order: i32) -> Result<(), String> {
        let used = [h.start.kind < 2, h.start.kind == 1];
        for (l, (list, _)) in self.named(s, h, order).iter().zip(used).enumerate().filter(|(_, (_, used))| *used) {
            let mut likely = h.frame_num as i32;
            let changes = h.changes[l].iter().all(|&c| self.changed(h, 1 << s.frame_num_len, &mut likely, c).is_some());
            if !changes || list.is_empty() || list.iter().any(Option::is_none) {
                return Err(MISSING.into());
            }
        }
        Ok(())
    }

    /// The lists of a slice, by the numbers of the pictures.
    fn taken_from(&self, s: &Sps, h: &Slice, order: i32) -> Lists {
        let lists = self.named(s, h, order).map(|l| l.iter().map(|i| i.and_then(|i| self.slots[i].as_ref())).collect::<Vec<_>>());
        Lists {
            other: lists[1].first().copied().flatten().map(|r| r.taken.clone()),
            of: lists.map(|l| l.iter().map(|r| r.map_or(0, |r| r.id)).collect()),
            spatial: h.spatial,
            first_mb: h.start.first_mb,
        }
    }

    /// Refuses a picture that marks one that is not there, keeps more than the stream may, or has the
    /// place of another one in the order of showing.
    // TODO(proof #1217): after a picture that passes at most `max_refs` pictures are held.
    fn check_marking(&self, s: &Sps, h: &Slice, order: i32) -> Result<(), String> {
        if h.idr {
            return Ok(());
        }
        if self.live().any(|(_, r)| r.poc[0].min(r.poc[1]) == order) {
            return Err("damaged H.264: two pictures with the same place".into());
        }
        if let Some(ops) = h.marking.adaptive.as_ref().filter(|_| h.reference) {
            let mut after = Dpb { slots: self.slots.clone(), ..Dpb::new() };
            let (_, _, found) = after.mark(ops, h, 1 << s.frame_num_len);
            if !found || after.live().count() >= s.max_refs.max(1) {
                return Err("damaged H.264: the marking of references does not fit".into());
            }
        }
        Ok(())
    }

    /// Runs the marking commands of a picture (clause 8.2.5.4). Returns its number if it becomes a
    /// long-term reference, whether it resets the order, and whether every picture named was there.
    fn mark(&mut self, ops: &[(u32, u32, u32)], h: &Slice, max: i32) -> (Option<u32>, bool, bool) {
        let (mut long, mut reset, mut found) = (None, false, true);
        for &(op, x, y) in ops {
            let short = |r: &Ref<F>| {
                r.long.is_none() && Self::pic_num(r, h.frame_num, max) == h.frame_num as i32 - (x as i32).wrapping_add(1)
            };
            let drop_long = |d: &mut Self, n: u32| {
                d.slots.iter_mut().filter(|r| r.as_ref().is_some_and(|r| r.long == Some(n))).for_each(|r| *r = None);
            };
            match op {
                1 => {
                    found &= self.live().any(|(_, r)| short(r));
                    self.slots.iter_mut().filter(|r| r.as_ref().is_some_and(short)).for_each(|r| *r = None);
                }
                2 => {
                    found &= self.live().any(|(_, r)| r.long == Some(x));
                    drop_long(self, x);
                }
                3 => {
                    let at = self.live().find(|(_, r)| short(r)).map(|(i, _)| i);
                    found &= at.is_some();
                    if let Some(i) = at {
                        drop_long(self, y);
                        if let Some(r) = &mut self.slots[i] {
                            r.long = Some(y);
                        }
                    }
                }
                // x is one more than the highest index that may stay.
                4 => {
                    let over = |r: &Ref<F>| r.long.is_some_and(|l| l >= x);
                    self.slots.iter_mut().filter(|r| r.as_ref().is_some_and(over)).for_each(|r| *r = None);
                }
                5 => {
                    self.slots = std::array::from_fn(|_| None);
                    (long, reset) = (None, true);
                }
                _ => {
                    drop_long(self, x);
                    long = Some(x);
                }
            }
        }
        (long, reset, found)
    }

    /// Marks references after a picture (clause 8.2.5) and keeps the picture if it is one. Returns
    /// whether the picture reset the order of everything after it.
    pub fn finish(&mut self, s: &Sps, h: &Slice, mut poc: [i32; 2], frame: F) -> bool {
        let max = 1i32 << s.frame_num_len;
        let (mut frame_num, mut long, mut reset) = (h.frame_num, None, false);
        if h.idr {
            self.slots = std::array::from_fn(|_| None);
            long = h.marking.long_idr.then_some(0);
        } else if let Some(ops) = h.marking.adaptive.as_ref().filter(|_| h.reference) {
            (long, reset, _) = self.mark(ops, h, max);
        } else if h.reference {
            self.slide(s.max_refs, h.frame_num, max);
        }
        if reset {
            let low = poc[0].min(poc[1]);
            poc = poc.map(|p| p.wrapping_sub(low));
            frame_num = 0;
            (self.prev_poc_msb, self.prev_poc_lsb) = (0, poc[0]);
        }
        let taken = Arc::new(std::mem::take(&mut self.taken));
        self.prev_reset = reset;
        self.prev_frame_num = frame_num;
        if h.reference {
            self.prev_ref_frame_num = frame_num;
            self.slide(SLOTS, frame_num, max);
            self.pictures += 1;
            if s.max_refs > 0 {
                self.put(Ref { frame, frame_num, long, poc, id: self.pictures, taken });
            }
        }
        reset
    }
}

/// Pictures with a side up to this were never tried on a card.
const SMALL: u32 = 16;

/// Checks the pictures of a stream as [`Stream::decode`] does before a core gets them, without a
/// card, and refuses units that are [`marked_damaged`]. With a parameter set for CABAC anywhere in it, every
/// slice of the stream is read to its end.
/// Returns how many pictures there are.
pub fn check_h264(packets: &[Vec<u8>]) -> Result<usize, String> {
    check_within(packets, CHECK_LIMIT)
}

pub(crate) fn check_within(packets: &[Vec<u8>], limit: Duration) -> Result<usize, String> {
    // Known before the first picture: a picture behind the set may take from one that comes before it.
    let cabac = packets.iter().any(|p| units(p).iter().any(|u| chooses_cabac(u) == Ok(true)));
    let mut s = Sets { cabac, ..Sets::new() };
    let mut dpb = Dpb::new();
    let mut n = 0;
    for p in packets {
        refuse_marked(p).map_err(|e| format!("picture {n}: {e}"))?;
        let Some((h, slices)) = s.read(p)? else { continue };
        let sps = s.of(&h)?;
        let poc = dpb.start(sps, &h).map_err(|e| format!("picture {n}: {e}"))?;
        let sent: Vec<u8> = slices.iter().flat_map(|u| [&[0, 0, 0, 1][..], u].concat()).collect();
        dpb.taken = check(&sent, &s, &dpb, &h, poc[0].min(poc[1]), limit).map_err(|e| format!("picture {n}: {e}"))?;
        dpb.finish(sps, &h, poc, ());
        n += 1;
    }
    Ok(n)
}

/// The parameter sets of a stream.
pub(crate) struct Sets {
    pub sps: Vec<Option<Sps>>,
    pub pps: Vec<Option<Pps>>,
    /// Whether the slices are read to their end: from the first set for CABAC on, because one changed
    /// bit can make a later one say CAVLC, or from the start if the caller knows that such a set comes.
    /// Without that, a block that takes its reference from a picture before the set is refused, because
    /// nobody read which pictures that one takes from.
    cabac: bool,
}

impl Sets {
    pub fn new() -> Self {
        Self { sps: vec![None; 32], pps: vec![None; 256], cabac: false }
    }

    /// Reads the parameter sets of one access unit, and returns its first slice header and slices.
    pub fn read<'a>(&mut self, packet: &'a [u8]) -> Result<Option<(Slice, Vec<&'a [u8]>)>, String> {
        self.take(units(packet).into_iter())
    }

    /// The sequence parameter set of a slice.
    fn of(&self, h: &Slice) -> Result<&Sps, String> {
        Ok(self.pps[h.pps].as_ref().and_then(|p| self.sps[p.sps].as_ref()).ok_or("missing SPS")?)
    }

    /// [`Self::read`] for units, of which none is empty.
    fn take<'a>(&mut self, units: impl Iterator<Item = &'a [u8]>) -> Result<Option<(Slice, Vec<&'a [u8]>)>, String> {
        let mut slices: Vec<&[u8]> = Vec::new();
        let mut first: Option<Slice> = None;
        for u in units {
            match u[0] & 31 {
                7 => {
                    let (id, s) = Sps::read(&mut Bits::new(&u[1..], usize::MAX))?;
                    self.sps[id] = Some(s);
                }
                8 => {
                    let (id, p) = Pps::read(&mut Bits::new(&u[1..], usize::MAX), &self.sps)?;
                    self.cabac |= p.cabac;
                    self.pps[id] = Some(p);
                }
                2..=4 => return Err("H.264 with data partitions".into()),
                1 | 5 => {
                    let h = Slice::read(u, &self.sps, &self.pps)?;
                    if h.redundant {
                        continue;
                    }
                    if first.is_none() {
                        first = Some(h);
                    } else if h.first_mb == 0 {
                        return Err("two pictures in one packet".into());
                    }
                    slices.push(u);
                }
                _ => {}
            }
        }
        Ok(first.map(|h| (h, slices)))
    }
}

/// State of one H.264 stream.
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
        // Stays until the check below is proven on a card with damaged files.
        refuse_cabac(packet)?;
        refuse_marked(packet)?;
        let Some((h, slices)) = self.sets.read(packet)? else { return Ok(None) };
        let pps = self.sets.pps[h.pps].clone().ok_or("missing PPS")?;
        let sps = self.sets.sps[pps.sps].clone().ok_or("missing SPS")?;
        if h.idr {
            self.dpb = Dpb::new();
        }
        if self.frames.as_ref().is_none_or(|f| *f.shape() != sps.shape()) {
            if !h.idr {
                return Err("the stream does not start with a key frame".into());
            }
            host.check_size(&sps.shape(), "H.264", SMALL)?;
            self.frames = Some(Frames::new(sps.shape()));
        }
        let poc = self.dpb.start(&sps, &h)?;
        let out = self.frames.as_mut().unwrap().take(host.mem())?;
        if !h.reference && !host.wanted {
            self.dpb.finish(&sps, &h, poc, out);
            return Ok(None);
        }
        let stream = host.stream(slices.iter().copied())?;
        // What is read here is the copy that the core gets.
        self.dpb.taken = check(&host.sent()[..stream.len()], &self.sets, &self.dpb, &h, poc[0].min(poc[1]), CHECK_LIMIT)?;
        let tables = write_tables(host.tables(TABLE_BYTES)?, &sps, &pps, &self.dpb, poc)?;
        let win = sps.window()?;
        let mut r = self.regs(&sps, &pps, &h, poc, &out, stream, tables)?;
        let pack = out.packer(16 * sps.height_mbs, sps.grey, [6, 4])?;
        let look = Look { win, depth: sps.depth, grey: sps.grey, colour: sps.colour };
        let frame = host.run(&mut r, look, Some(&pack))?;
        let reset = self.dpb.finish(&sps, &h, poc, out);
        Ok(Some(Coded {
            frame,
            order: poc[0].min(poc[1]),
            first: h.idr || reset,
            // A picture that resets the order comes after all earlier ones, and starts at zero.
            restart_after: reset,
            reorder: sps.reorder,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn regs(&self, s: &Sps, p: &Pps, h: &Slice, poc: [i32; 2], out: &Frame, stream: Span, tables: Span) -> Result<Regs, String> {
        let mut r = Regs::new();
        regs::common(&mut r);
        r.flag(regs::TILED_LSB, true);
        r.set(regs::TAB_SWAP, 3);
        r.set(regs::DEC_MODE, 15);
        r.flag(regs::L2_SHAPER, true);
        r.flag(regs::PIC_ORDER_COUNT, !s.baseline);
        r.flag(regs::WRITE_MVS, !s.baseline && h.reference);
        r.flag(regs::PIC_TOPFIELD, true);
        r.set(regs::WIDTH_IN_CBS, 2 * s.width_mbs);
        r.set(regs::HEIGHT_IN_CBS, 2 * s.height_mbs);
        r.set(regs::REF_FRAMES, s.max_refs as u32);
        r.set_signed(regs::CH_QP_OFFSET, p.chroma_qp[0]);
        r.set_signed(regs::CH_QP_OFFSET2, p.chroma_qp[1]);
        r.flag(regs::SCALING_LIST, s.scaling.is_some() || p.scaling.is_some());
        r.set(f::FRAME_NUM, h.frame_num);
        r.set(f::FRAME_NUM_LEN, s.frame_num_len);
        r.set(f::WEIGHT_BIPRED, p.weight_bipred);
        r.flag(f::WEIGHT_PRED, p.weight_pred);
        r.flag(f::DIRECT_8X8, s.direct_8x8);
        r.flag(f::GREY, s.grey);
        r.set(regs::DEPTH_Y, s.depth - 8);
        r.set(regs::DEPTH_C, s.depth - 8);
        // The second lock behind `refuse_cabac`: it looks at the set that is really used.
        if p.cabac {
            return Err("H.264 with CABAC coding".into());
        }
        r.flag(f::CABAC, false);
        r.set(f::IDR_PIC_ID, h.idr_pic_id);
        r.flag(f::IDR, h.idr);
        r.set(f::MARKING_LEN, h.marking_bits);
        r.flag(f::TRANSFORM_8X8, p.transform_8x8);
        r.flag(f::REDUNDANT_COUNT, p.redundant);
        r.flag(f::FILTER_CONTROL, p.filter_control);
        r.flag(f::CONST_INTRA, p.const_intra);
        r.set(regs::HDR_SKIP_LENGTH, h.order_bits);
        r.set(regs::REFIDX0_ACTIVE, p.refs[0] & 31);
        r.set(regs::REFIDX1_ACTIVE, p.refs[1] & 31);
        r.set(f::PPS_ID, h.pps as u32);
        r.set(regs::MAX_CB_SIZE, 4);
        r.set(regs::MIN_CB_SIZE, 3);
        r.set_signed(regs::INIT_QP, p.init_qp);
        r.flag(regs::START_CODE, true);
        r.word(20, 4 * s.width_mbs << 16 | 4 * s.height_mbs);
        // The six-tap filter of the luma samples: 1, -5, 20.
        r.word(49, 0x007f_b050);
        r.set(regs::APF_THRESHOLD, 8);
        r.flag(regs::WR_4K_DIS, true);
        r.word(394, 0x0101_0000);
        r.set(regs::PP_IN_FORMAT, 1);
        self.dpb_regs(&mut r, s, h, poc[0].min(poc[1]), out)?;
        r.word(regs::STREAM_LEN, stream.len() as u32);
        r.word(regs::STREAM_BUF_LEN, stream.len() as u32 + 1);
        r.addr(base::STREAM, stream);
        r.addr(base::TABLES, tables);
        Ok(r)
    }

    fn dpb_regs(&self, r: &mut Regs, s: &Sps, h: &Slice, poc: i32, out: &Frame) -> Result<(), String> {
        let lists = self.dpb.lists(h.frame_num, poc, 1 << s.frame_num_len);
        for i in 0..SLOTS {
            let [p, b0, b1] = [0, 1, 2].map(|l| lists[l].get(i).copied().unwrap_or(i) as u32);
            let (reg, bit) = if i < 4 { (47, 10 + 5 * i) } else { (10 + (i - 4) / 6, 5 * ((i - 4) % 6)) };
            r.set(regs::Field(reg as u16, bit as u8, 5), p);
            for (k, v) in [b0, b1].into_iter().enumerate() {
                r.set(regs::Field((14 + i / 3) as u16, (10 * (i % 3) + 5 * k) as u8, 5), v);
            }
        }
        out.as_output(r)?;
        // A slot without a picture points at one the core may read, so that a damaged stream
        // cannot send it anywhere else.
        let spare = self.dpb.live().next().map_or(out, |(_, d)| &d.frame);
        let (mut valid, mut long) = (0u32, 0u32);
        for (i, slot) in self.dpb.slots.iter().enumerate() {
            slot.as_ref().map_or(spare, |d| &d.frame).as_reference(r, i)?;
            if let Some(d) = slot {
                valid |= 1 << (31 - i);
                long |= u32::from(d.long.is_some()) << (31 - i);
                r.set(regs::Field((30 + i / 2) as u16, (16 * (i % 2)) as u8, 16), d.long.unwrap_or(d.frame_num) & 0xffff);
            }
        }
        r.word(38, long);
        r.word(39, valid);
        Ok(())
    }
}

fn write_tables(to: &mut DmaBuf, s: &Sps, p: &Pps, dpb: &Dpb<Arc<Frame>>, poc: [i32; 2]) -> Result<Span, String> {
    let mut t: Vec<u8> = Vec::with_capacity(TABLE_BYTES);
    t.extend(CABAC.iter().flatten().map(|&v| v as u8));
    swap_words(&mut t);
    for slot in &dpb.slots {
        for v in slot.as_ref().map_or([0; 2], |r| r.poc) {
            t.extend(v.to_le_bytes());
        }
    }
    t.extend(poc[0].min(poc[1]).to_le_bytes());
    t.extend([0; 12]);
    let scaling = p.scaling.as_ref().or(s.scaling.as_ref()).unwrap_or(&Scaling::FLAT);
    let mut m: Vec<u8> = Vec::with_capacity(224);
    for l in &scaling.small {
        let mut raster = [0; 16];
        ZIGZAG_4X4.iter().zip(l).for_each(|(&at, &v)| raster[usize::from(at)] = v);
        m.extend(raster);
    }
    for l in &scaling.large {
        let mut raster = [0; 64];
        ZIGZAG_8X8.iter().zip(l).for_each(|(&at, &v)| raster[usize::from(at)] = v);
        m.extend(raster);
    }
    swap_words(&mut m);
    t.extend(m);
    debug_assert_eq!(t.len(), TABLE_BYTES);
    to.bytes_mut()[..t.len()].copy_from_slice(&t);
    to.span(0, TABLE_BYTES)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn cabac_streams_are_refused_wherever_the_parameter_set_is() {
        let packet = |pps: &[u8]| [&[0, 0, 0, 1, 0x67, 77, 0, 40, 0, 0, 1, 0x68][..], pps, &[0, 0, 1, 0x65, 0x88, 0x80]].concat();
        // Set number, sequence number, then the flag.
        assert!(refuse_cabac(&packet(&[0b1100_1110])).is_ok());
        assert!(refuse_cabac(&packet(&[0b1110_1110])).unwrap_err().contains("CABAC"));
        assert!(refuse_cabac(&packet(&[0b0010_0101, 0x80])).is_ok());
        assert!(refuse_cabac(&packet(&[0b0010_0110, 0x80])).unwrap_err().contains("CABAC"));
        // From such a set on the slices are read, also behind one that says CAVLC.
        let set = |pps: &[u8]| [&[0, 0, 0, 1, 0x68][..], pps].concat();
        let mut sets = Sets::new();
        for (pps, cabac) in [([0b1100_1110, 0x38, 0x80], false), ([0b1110_1110, 0x38, 0x80], true), ([0b1100_1110, 0x38, 0x80], true)] {
            assert!(sets.read(&set(&pps)).unwrap().is_none());
            assert_eq!(sets.cabac, cabac);
        }
        // Two sets, the second for CABAC, and one that ends too early.
        assert!(refuse_cabac(&[packet(&[0b1100_1110]), packet(&[0b0101_1110])].concat()).is_err());
        assert!(refuse_cabac(&packet(&[0x01])).is_err());
        assert!(refuse_cabac(&[0, 0, 1, 0x65, 1, 2]).is_ok());
    }

    #[test]
    fn a_card_gets_no_cabac_and_no_tiny_picture() {
        use crate::soft::{small_video, CABAC, CAVLC};
        let (track, file) = small_video([90, 60], &CAVLC);
        assert!(for_card(&track, &file));
        let (cabac, _) = small_video([90, 60], &CABAC);
        assert!(!for_card(&cabac, &file));
        // The set for CABAC comes in the stream itself, before the last picture.
        let mut sneaky = track.clone();
        let unit = [&[0, 0, 0, 4, 0x68][..], &CABAC].concat();
        let last = sneaky.samples[1].offset;
        let bad = [&file[..last], &unit, &file[last..]].concat();
        sneaky.samples[1].size += unit.len();
        assert!(!for_card(&sneaky, &bad));
        // 32 x 16
        let mut tiny = track.clone();
        tiny.params.sps[0].splice(4.., [0xdc, 0xb9]);
        assert!(!for_card(&tiny, &file));
        // A sample that is cut short.
        assert!(!for_card(&track, &file[..file.len() - 1]));
        // A set in the file's header whose first bit says that it is damaged.
        for set in 0..2 {
            let mut marked = track.clone();
            [&mut marked.params.sps, &mut marked.params.pps][set][0][0] ^= 0x80;
            assert!(!for_card(&marked, &file), "set {set}");
        }
    }

    /// The first bit, which makes a file one for the processor, does not hide a set for CABAC.
    #[test]
    fn a_set_for_cabac_with_its_first_bit_set_still_refuses_the_card() {
        use crate::soft::{CABAC, CAVLC};
        for head in [0x68, 0xe8] {
            let (cavlc, cabac) = ([&[head][..], &CAVLC].concat(), [&[head][..], &CABAC].concat());
            assert_eq!((chooses_cabac(&cavlc), chooses_cabac(&cabac)), (Ok(false), Ok(true)), "{head:#x}");
            assert!(refuse_cabac(&[&[0, 0, 1][..], &cabac].concat()).unwrap_err().contains("CABAC"));
        }
    }

    fn sps() -> Sps {
        Sps {
            baseline: false,
            depth: 8,
            grey: false,
            frame_num_len: 4,
            poc_type: 0,
            poc_lsb_len: 4,
            delta_always_zero: true,
            offset_non_ref: 0,
            offset_bottom: 0,
            offset_ref: Vec::new(),
            max_refs: 3,
            width_mbs: 4,
            height_mbs: 4,
            direct_8x8: true,
            crop: [0; 4],
            scaling: None,
            reorder: 2,
            colour: Colour::VIDEO,
        }
    }

    fn slice(frame_num: u32, poc_lsb: i32) -> Slice {
        Slice {
            pps: 0,
            idr: false,
            reference: true,
            first_mb: 0,
            frame_num,
            idr_pic_id: 0,
            poc_lsb,
            delta_poc: [0; 2],
            redundant: false,
            marking: Marking::default(),
            order_bits: 0,
            marking_bits: 0,
            start: Start { kind: 0, refs: [1; 2], init: 0, qp: 26, first_mb: 0, bit: 0 },
            changes: [Vec::new(), Vec::new()],
            weights: None,
            spatial: false,
            filter: Filter::default(),
        }
    }

    #[test]
    fn a_slice_without_its_references_goes_nowhere() {
        let s = sps();
        let d = started(&s, 2);
        let with = |kind, n, changes: &[(u32, u32)]| Slice {
            start: Start { kind, refs: [n; 2], ..slice(2, 4).start },
            changes: [changes.to_vec(), Vec::new()],
            ..slice(2, 4)
        };
        let check = |d: &Dpb<u32>, h: &Slice| d.check_references(&s, h, 4);
        // A block could name every place of a list, so there is none without a picture.
        assert!(check(&d, &with(0, 3, &[])).is_err());
        for (kind, n) in [(0, 1), (0, 2), (1, 2), (2, 1)] {
            assert_eq!(check(&d, &with(kind, n, &[])), Ok(()), "{kind} {n}");
        }
        // The one before, and the first one in front of it.
        assert_eq!(check(&d, &with(0, 2, &[(0, 0)])), Ok(()));
        assert_eq!(check(&d, &with(0, 2, &[(0, 1)])), Ok(()));
        // One that was never there, by its number or as a long-term picture.
        for change in [(0, 4), (2, 0)] {
            assert!(check(&d, &with(0, 1, &[change])).is_err(), "{change:?}");
            assert!(check(&d, &with(0, 2, &[change])).is_err(), "{change:?}");
        }
        assert!(check(&Dpb::new(), &with(0, 1, &[])).is_err());
        assert!(check(&Dpb::new(), &with(1, 1, &[])).is_err());
        assert_eq!(check(&Dpb::new(), &with(2, 1, &[])), Ok(()));
    }

    #[test]
    fn a_picture_that_does_not_fit_the_ones_before_goes_nowhere() {
        let s = sps();
        // Frame numbers: the next one and no other, and a key frame starts at 0.
        let after = |h: &Slice| started(&s, 3).start(&s, h);
        assert_eq!(after(&slice(3, 6)), Ok([6; 2]));
        for n in [0, 1, 2, 4, 15] {
            assert!(after(&slice(n, 6)).is_err(), "{n}");
        }
        assert_eq!(after(&Slice { idr: true, ..slice(0, 0) }), Ok([0; 2]));
        assert!(after(&Slice { idr: true, ..slice(1, 0) }).is_err());
        assert!(after(&Slice { idr: true, reference: false, ..slice(0, 0) }).is_err());

        // The second change of a list with one place names nobody, which the list does not show.
        let d = started(&s, 3);
        let with = |changes: &[(u32, u32)]| Slice {
            start: Start { kind: 0, refs: [1, 0], ..slice(3, 6).start },
            changes: [changes.to_vec(), Vec::new()],
            ..slice(3, 6)
        };
        assert_eq!(d.check_references(&s, &with(&[(0, 0), (0, 1)]), 6), Ok(()));
        assert_eq!(d.named(&s, &with(&[(0, 0), (0, 6)]), 6)[0].len(), 1);
        assert!(d.check_references(&s, &with(&[(0, 0), (0, 6)]), 6).is_err());

        // The lists by the numbers of the pictures, the last one first.
        assert_eq!(d.taken_from(&s, &Slice { start: Start { refs: [3, 0], ..slice(3, 6).start }, ..slice(3, 6) }, 6).of, [vec![3, 2, 1], vec![]]);

        // Marking: only pictures that are there, and no more kept than the stream may.
        let marking = |ops: &[(u32, u32, u32)], order| {
            d.check_marking(&s, &Slice { marking: Marking { long_idr: false, adaptive: Some(ops.to_vec()) }, ..slice(3, 6) }, order)
        };
        assert_eq!(marking(&[(1, 0, 0)], 6), Ok(()));
        assert_eq!(marking(&[(1, 0, 0), (1, 1, 0)], 6), Ok(()));
        for bad in [&[(1, 0, 0), (1, 0, 0)][..], &[(1, 3, 0)], &[(2, 0, 0)], &[(3, 5, 0)], &[(3, 0, 0)], &[]] {
            assert!(marking(bad, 6).is_err(), "{bad:?}");
        }
        assert_eq!(marking(&[(5, 0, 0)], 6), Ok(()));
        assert!(marking(&[(1, 0, 0)], 4).unwrap_err().contains("same place"));
    }

    /// 64x48, 8 pictures in CAVLC: P and B with up to 4 references, changed lists and marking, two
    /// slices each.
    pub(crate) const CAVLC_INTER: &str = "\
        000000016764000aacd9447b011000000300100000030100f12259600000000168c938212c8b000001658884017a2111500604712f0e\
        0003dfe004bd271e57da07482643229fc8fa097a5c7abecc41873ad23be9331647bd73d0ae8de9e5964e3ce29530e9d9ed7f3628767b\
        42023312070140c00ce69c263c6ecf992f671f9e05f920dc20f774057ad6e14a64414572135b7a71d4a115011fdd87f0595c322bfa3e\
        bff0031eb9eafb3de79a8f49f767e6c74ecf6cc5cca949c8d593951d1bdeea8f36548df40010986d2e6ee7908de5c1cb37ce27dcfce2\
        7a3a3c74f0b3e8f378e3ff9c40eb37ce28ab88a81350ac3c400017cc315adfbbfd029ba539e57fa0d899042eb7f2bf837a49363a7bac\
        e75a477d2292a61fedbe48dde294afeda2924d8f53cdb73a3d03ca3cdb87a79f6f41d41401501834f60d37014a9a1482b9c41710a51b\
        530c275429fffdf86d7a9b5cd47390b6d986e1199bdeffe7e11c455dda85fe056c8d4043cb9e57dba0ed8df7ff20c7aefafb356be77e\
        7575a5cf9edad683aa78d2cb79b3def3a3cf2d65c79f9b1d3b3db1e6c53a37d01883841150f82c4ac4762829ae3fc72fff7e285c450d\
        156e8ea3462d19f950f60e54e75b4e9ef78a0accf1a2a8003e10fb0585f3fc4041a2042de1816681c301cd059718157165c282ae5e1f\
        fe0acff1e1f2818062f3f366ee795bb98b51e246000203a9830000405220ffe6bbc2c440b1461ffe815fb7ff12710000900be7d644c5\
        73c3cc57380000016512221005ee3ff0e1a836034168bdc5e07984c80e1c0a108c08303cf2555879e5800213c948c81a92631162a032\
        c040462ffff41bcdf0555d82c0f2184128519c8d4b25dcc203faa6c081116590223dcec03ffe3a280e6cd60c44cb381c000401700008\
        100581d0e90e582391d86796300946563ed4b20362ff00fe1acdf028b46bb08303c83080043040ba7bb16bae773ee3fa48dcc444c52c\
        802395738000000001419a236c13f9e1009ce5088910008035b4c328069ef3d8c80053a22a7ec148880000014112688db04e58000000\
        01419e417819ef5147222000000141127905e0672c00000001019e626a0ee26000000101127989a83b9600000001419a6635082d1329\
        802b898000000141126998d420b44ca600ae5800000001419e846e51128ee26000000141127a11b9444a339600000001019ea56a0ee2\
        6000000101127a95a83b9600000001419aa735082d9329803b97ce58ec77bc77bfc332bbbc00d51df51df700000141126a9cd420b64c\
        a600ee58";

    /// Whether a core takes the file that has these units for each picture.
    fn taken(pictures: &[Vec<Vec<u8>>]) -> bool {
        let (mut track, _) = crate::soft::small_video([90, 60], &crate::soft::CAVLC);
        let (mut file, sample) = (Vec::new(), track.samples[0].clone());
        (track.params.sps, track.params.pps, track.samples) = Default::default();
        for units in pictures {
            let offset = file.len();
            units.iter().for_each(|u| file.extend([&(u.len() as u32).to_be_bytes()[..], u].concat()));
            track.samples.push(crate::mp4::Mp4Sample { offset, size: file.len() - offset, ..sample.clone() });
        }
        for_card(&track, &file)
    }

    /// The units of each picture of [`CAVLC_INTER`].
    fn cavlc_pictures() -> Vec<Vec<Vec<u8>>> {
        let bytes: Vec<u8> = (0..CAVLC_INTER.len() / 2).map(|i| u8::from_str_radix(&CAVLC_INTER[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut good: Vec<Vec<Vec<u8>>> = vec![Vec::new()];
        for u in units(&bytes) {
            let first = matches!(u[0] & 31, 1 | 5) && u[1] & 0x80 != 0;
            if first && good.last().unwrap().iter().any(|u| matches!(u[0] & 31, 1 | 5)) {
                good.push(Vec::new());
            }
            good.last_mut().unwrap().push(u.to_vec());
        }
        assert_eq!(good.len(), 8);
        good
    }

    /// Everything else in the unit is as before, so its first bit alone keeps the file from a core.
    #[test]
    fn a_cavlc_file_with_the_first_bit_of_a_unit_set_is_for_the_processor() {
        let good = cavlc_pictures();
        assert!(taken(&good));
        for k in 0..good.len() {
            for u in 0..good[k].len() {
                let mut p = good.clone();
                p[k][u][0] ^= 0x80;
                assert!(!taken(&p), "picture {k}, unit {u}");
            }
            // Side data and the end of a sequence, which no core gets, tell the same about the file.
            for (unit, fits) in [([0x06, 0x80], true), ([0x86, 0x80], false), ([0x0c, 0x80], true), ([0x8c, 0x80], false)] {
                let mut p = good.clone();
                p[k].insert(0, unit.to_vec());
                assert_eq!(taken(&p), fits, "picture {k}, {unit:x?}");
            }
        }
    }

    #[test]
    fn a_cavlc_file_with_a_lost_reference_is_for_the_processor() {
        let good = cavlc_pictures();
        assert!(taken(&good));
        for k in 0..7 {
            let mut p = good.clone();
            let reference = p.remove(k).iter().any(|u| matches!(u[0] & 31, 1 | 5) && u[0] & 0x60 != 0);
            // (without one that is no reference, the stream is a legal one)
            assert_eq!(!taken(&p), reference, "picture {k}");
            let mut twice = good.clone();
            twice.insert(k + 1, good[k].clone());
            assert_eq!(!taken(&twice), reference && k > 0, "picture {k} twice");
        }
        // Two pictures in the wrong order, and a file that starts later.
        let mut p = good.clone();
        p.swap(1, 2);
        assert!(!taken(&p));
        let sets = good[0].iter().filter(|u| matches!(u[0] & 31, 7 | 8)).cloned().collect::<Vec<_>>();
        assert!(!taken(&[&[sets][..], &good[1..]].concat()));
    }

    #[test]
    fn cavlc_slices_that_contradict_each_other_go_nowhere() {
        use crate::soft::{small_video, CAVLC};
        let (t, _) = small_video([90, 60], &CAVLC);
        // Four macroblocks; the bits: first macroblock, I, set 0, frame number, IDR number, marking, QP, data.
        let unit = |bits: &str| {
            let bits: String = bits.chars().filter(|c| *c != ' ').collect();
            let bytes = bits.as_bytes().chunks(8).map(|c| c.iter().enumerate().fold(0, |v, (i, b)| v | (b - b'0') << (7 - i)));
            [0, 0, 1, 0x65].into_iter().chain(bytes).collect::<Vec<u8>>()
        };
        let sets = [&[0, 0, 1], &t.params.sps[0][..], &[0, 0, 1], &t.params.pps[0]].concat();
        let first = unit("1 0001000 1 0000 1 00 1 1111111111");
        let with = |more: &[&str]| check_h264(&[more.iter().fold([&sets[..], &first].concat(), |v, b| [v, unit(b)].concat())]);
        assert_eq!(with(&["011 0001000 1 0000 1 00 1 1111111111"]), Ok(1));
        // Another IDR number, another frame number, other marking.
        for bad in ["011 0001000 1 0000 010 00 1 11111111", "011 0001000 1 0001 1 00 1 1111111111", "011 0001000 1 0000 1 01 1 1111111111"] {
            assert!(with(&[bad]).unwrap_err().contains("do not agree"), "{bad}");
        }
        let (second, third) = ("010 0001000 1 0000 1 00 1 1111111111", "011 0001000 1 0000 1 00 1 1111111111");
        assert_eq!(with(&[second, third]), Ok(1));
        assert!(with(&[third, second]).unwrap_err().contains("out of order"));
        assert!(with(&["00101 0001000 1 0000 1 00 1 1111111111"]).unwrap_err().contains("out of order"));
    }

    /// Runs a picture through the buffer as `Stream::decode` does; returns its order and reset.
    fn step(d: &mut Dpb<u32>, s: &Sps, h: &Slice, frame: u32) -> (i32, bool) {
        if h.idr {
            *d = Dpb::new();
        }
        d.fill_gap(s, h);
        let poc = d.order(s, h);
        (poc[0], d.finish(s, h, poc, frame))
    }

    fn started(s: &Sps, n: u32) -> Dpb<u32> {
        let mut d = Dpb::new();
        step(&mut d, s, &Slice { idr: true, ..slice(0, 0) }, 100);
        for k in 1..n {
            step(&mut d, s, &slice(k, 2 * k as i32), 100 + k);
        }
        d
    }

    fn frames(d: &Dpb<u32>) -> Vec<u32> {
        let mut f: Vec<u32> = d.live().map(|(_, r)| r.frame).collect();
        f.sort();
        f
    }

    #[test]
    fn the_oldest_short_reference_leaves_and_the_others_keep_their_slot() {
        let s = sps();
        let mut d = started(&s, 3);
        assert_eq!(frames(&d), [100, 101, 102]);
        let slot = d.live().find(|(_, r)| r.frame == 102).unwrap().0;
        step(&mut d, &s, &slice(3, 6), 103);
        assert_eq!(frames(&d), [101, 102, 103]);
        assert_eq!(d.live().find(|(_, r)| r.frame == 102).unwrap().0, slot);
        step(&mut d, &s, &Slice { reference: false, ..slice(4, 5) }, 104);
        assert_eq!(frames(&d), [101, 102, 103]);
    }

    #[test]
    fn order_counts_on_when_its_low_bits_or_the_frame_number_wrap() {
        let s = sps();
        let mut d = started(&s, 7);
        assert_eq!(step(&mut d, &s, &slice(7, 14), 1).0, 14);
        assert_eq!(step(&mut d, &s, &slice(8, 2), 1).0, 18);
        // a late picture from before the wrap
        assert_eq!(step(&mut d, &s, &Slice { reference: false, ..slice(9, 15) }, 1).0, 15);
        let two = Sps { poc_type: 2, ..sps() };
        let mut d = started(&two, 16);
        assert_eq!(step(&mut d, &two, &slice(0, 0), 1).0, 32);
        assert_eq!(step(&mut d, &two, &Slice { reference: false, ..slice(1, 0) }, 1).0, 33);
    }

    #[test]
    fn lists_start_near_the_picture() {
        let s = sps();
        let mut d = started(&s, 1);
        step(&mut d, &s, &slice(1, 8), 101);
        step(&mut d, &s, &slice(2, 4), 102);
        let of = |d: &Dpb<u32>, l: &[usize]| l.iter().map(|&i| d.slots[i].as_ref().unwrap().frame).collect::<Vec<_>>();
        let [p, l0, l1] = d.lists(3, 6, 16);
        assert_eq!(of(&d, &p), [102, 101, 100]);
        assert_eq!(of(&d, &l0), [102, 100, 101]);
        assert_eq!(of(&d, &l1), [101, 102, 100]);
        // with all references on one side the second list differs by its first two entries
        let [_, l0, l1] = d.lists(3, 10, 16);
        assert_eq!(of(&d, &l0), [101, 102, 100]);
        assert_eq!(of(&d, &l1), [102, 101, 100]);
    }

    #[test]
    fn marking_commands_drop_keep_and_reset() {
        let s = sps();
        let mark = |ops: &[(u32, u32, u32)]| Marking { long_idr: false, adaptive: Some(ops.to_vec()) };
        // drop the picture before this one; keep the one before that as long-term picture 0
        let mut d = started(&s, 3);
        step(&mut d, &s, &Slice { marking: mark(&[(1, 0, 0), (4, 1, 0), (3, 1, 0)]), ..slice(3, 6) }, 103);
        assert_eq!(frames(&d), [100, 101, 103]);
        assert_eq!(d.live().find(|(_, r)| r.frame == 101).unwrap().1.long, Some(0));
        // long-term pictures do not slide out
        for k in 4..8 {
            step(&mut d, &s, &slice(k, 2 * k as i32), 100 + k);
        }
        assert_eq!(frames(&d), [101, 106, 107]);
        let (_, reset) = step(&mut d, &s, &Slice { marking: mark(&[(5, 0, 0)]), ..slice(8, 0) }, 108);
        assert!(reset);
        assert_eq!(frames(&d), [108]);
        assert_eq!(step(&mut d, &s, &slice(1, 2), 109).0, 2);
    }

    #[test]
    fn skipped_frame_numbers_are_filled_from_the_last_reference() {
        let s = sps();
        let mut d = started(&s, 3);
        step(&mut d, &s, &slice(5, 10), 105);
        assert_eq!(frames(&d), [102, 102, 105]);
        let mut n: Vec<u32> = d.live().map(|(_, r)| r.frame_num).collect();
        n.sort();
        assert_eq!(n, [3, 4, 5]);
    }

    #[test]
    fn no_marking_overfills_the_slots() {
        let s = Sps { max_refs: 16, frame_num_len: 8, ..sps() };
        let mut d = started(&s, 1);
        for k in 1..60 {
            let marking = Marking { long_idr: false, adaptive: Some(vec![(6, k % 20, 0)]) };
            step(&mut d, &s, &Slice { marking, ..slice(k, 0) }, k);
            assert!(d.live().count() <= SLOTS);
            assert!(d.live().any(|(_, r)| r.frame == k));
        }
    }

    #[test]
    fn ten_bits_a_sample_are_read_and_nine_or_unequal_ones_refused() {
        // profile 110, level 3, 4:2:0, the two depths, then 352x288 with one reference
        let read = |depths: &str| {
            let head = [110u8, 0, 30].map(|b| format!("{b:08b}")).concat();
            let bits = format!("{head}1010{depths}001011010000001011000001001011001");
            let bytes: Vec<u8> = (0..bits.len()).step_by(8).map(|i| {
                let b = &bits[i..bits.len().min(i + 8)];
                u8::from_str_radix(&format!("{b:0<8}"), 2).unwrap()
            }).collect();
            Sps::read(&mut Bits::new(&bytes, usize::MAX))
        };
        for (depths, want) in [("11", 8), ("011011", 10)] {
            let (_, s) = read(depths).unwrap();
            assert_eq!((s.depth, s.shape().depth, s.width_mbs, s.height_mbs), (want, want, 22, 18));
        }
        for bad in ["010010", "0111", "1011", "0010100101"] {
            assert!(read(bad).unwrap_err().contains("unequal depths"), "{bad}");
        }
    }

    #[test]
    fn damaged_parameter_sets_are_refused() {
        // 1920x1088 High from a common encoder, without its usability block
        let good = [100, 0, 40, 0xac, 0xd9, 0x40, 0x78, 0x02, 0x27, 0xe5, 0x80];
        if let Ok((_, s)) = Sps::read(&mut Bits::new(&good, 64)) {
            assert!(s.width_mbs <= 256 && s.height_mbs <= 256);
        }
        for n in 0..good.len() - 3 {
            assert!(Sps::read(&mut Bits::new(&good[..n], 64)).is_err(), "{n} bytes");
        }
    }
}
