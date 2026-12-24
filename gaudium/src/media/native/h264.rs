//! H.264 on a decoder core. The core parses slices itself; this side reads the parameter sets and
//! the start of each slice header, works out picture order and reference marking (ITU-T H.264,
//! clause 8.2), and gives the core the reference frames and their initial order.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::bits::{payload, units, Bits};
use super::h264_check::{self, Rules};
use super::h264_tables::CABAC;
use super::jpeg::{swap_words, ZIGZAG_8X8};
use super::mem::{DmaBuf, Span};
use super::picture::{Frame, Frames, Shape, Window};
use super::regs::{self, base, h264 as f, Regs};
use super::{Coded, Host, Look};
use crate::media::Colour;

/// Context start values, picture order of 16 references and the current picture, scaling matrices.
const TABLE_BYTES: usize = 3680 + 36 * 4 + 6 * 16 + 2 * 64;
const SLOTS: usize = 16;
/// Bytes of a slice header that are looked at.
const HEADER: usize = 1024;

const ZIGZAG_4X4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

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
struct Scaling {
    small: [[u8; 16]; 6],
    large: [[u8; 64]; 2],
}

impl Scaling {
    const FLAT: Self = Self { small: [[16; 16]; 6], large: [[16; 64]; 2] };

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
struct Sps {
    baseline: bool,
    depth: u32,
    grey: bool,
    frame_num_len: u32,
    poc_type: u32,
    poc_lsb_len: u32,
    delta_always_zero: bool,
    offset_non_ref: i32,
    offset_bottom: i32,
    offset_ref: Vec<i32>,
    max_refs: usize,
    width_mbs: u32,
    height_mbs: u32,
    direct_8x8: bool,
    crop: [u32; 4],
    scaling: Option<Scaling>,
    /// How many decoded pictures can wait for one that is shown earlier.
    reorder: usize,
    colour: Colour,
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
        b.flag()?; // gaps in frame_num are filled whether they are announced or not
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

    fn window(&self) -> Result<Window, String> {
        let (w, h) = (16 * self.width_mbs, 16 * self.height_mbs);
        let [l, r, t, b] = self.crop.map(|c| c * if self.grey { 1 } else { 2 });
        if l + r + 2 > w || t + b + 2 > h {
            return Err("crop leaves no picture".into());
        }
        // The output unit starts at even positions.
        Ok(Window { x: l & !1, y: t & !1, width: w - r - (l & !1), height: h - b - (t & !1) })
    }

    fn shape(&self) -> Shape {
        let motion = self.width_mbs as usize * self.height_mbs as usize * 80;
        Shape { width: 16 * self.width_mbs, height: 16 * self.height_mbs, depth: self.depth, motion }
    }
}

#[derive(Clone, Debug)]
struct Pps {
    sps: usize,
    cabac: bool,
    order_present: bool,
    refs: [u32; 2],
    weight_pred: bool,
    weight_bipred: u32,
    init_qp: i32,
    chroma_qp: [i32; 2],
    filter_control: bool,
    const_intra: bool,
    redundant: bool,
    transform_8x8: bool,
    scaling: Option<Scaling>,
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

/// Refuses a packet with a picture parameter set for CABAC, whoever would decode it. Damaged CABAC
/// data can send a core to context memory that nothing has written since the card was reset; the
/// driver answers that memory error with a reset of the whole card.
// TODO(rusty-bends-overhaul): no slice of a stream with a CABAC parameter set is given to a core.
pub(in crate::media) fn refuse_cabac(packet: &[u8]) -> Result<(), String> {
    for u in units(packet).into_iter().filter(|u| u[0] & 31 == 8) {
        let mut b = Bits::new(&u[1..], HEADER);
        (b.ue()?, b.ue()?);
        if b.flag()? {
            return Err("H.264 with CABAC coding is refused, because a damaged file of this kind can reset the card; \
                        send the video as HEVC or as single pictures"
                .into());
        }
    }
    Ok(())
}

/// Reference marking commands of a slice (clause 7.3.3.3).
#[derive(Clone, Debug, Default, PartialEq)]
struct Marking {
    long_idr: bool,
    adaptive: Option<Vec<(u32, u32, u32)>>,
}

#[derive(Clone, Debug)]
struct Slice {
    pps: usize,
    idr: bool,
    reference: bool,
    first_mb: u32,
    frame_num: u32,
    idr_pic_id: u32,
    poc_lsb: i32,
    delta_poc: [i32; 2],
    redundant: bool,
    marking: Marking,
    order_bits: u32,
    marking_bits: u32,
    /// For CABAC: what the slice data depends on, and its first byte in the unit's payload.
    data: Option<(h264_check::Start, usize)>,
}

impl Slice {
    fn read(unit: &[u8], sps: &[Option<Sps>], pps: &[Option<Pps>]) -> Result<Self, String> {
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
        if is_b {
            b.flag()?;
        }
        let mut refs = p.refs;
        if slice_type < 2 && b.flag()? {
            refs[0] = 1 + b.ue_max(15, "references")?;
            if is_b {
                refs[1] = 1 + b.ue_max(15, "references")?;
            }
        }
        let lists = [slice_type < 2, is_b];
        let last_num = (1 << s.frame_num_len) - 1;
        for (_, n) in lists.iter().zip(refs).filter(|(&l, _)| l) {
            if b.flag()? {
                let mut changes = 0;
                loop {
                    match b.ue_max(3, "list change")? {
                        3 => break,
                        2 => b.ue_max(15, "long-term picture")?,
                        _ => b.ue_max(last_num, "picture difference")?,
                    };
                    changes += 1;
                    if changes > n {
                        return Err("more list changes than references".into());
                    }
                }
            }
        }
        if p.weight_pred && slice_type == 0 || p.weight_bipred == 1 && is_b {
            b.ue_max(7, "weight scale")?;
            if !s.grey {
                b.ue_max(7, "weight scale")?;
            }
            for (_, n) in lists.iter().zip(refs).filter(|(&l, _)| l) {
                for _ in 0..n {
                    if b.flag()? {
                        b.se_in(-128, 127, "weight")?;
                        b.se_in(-128, 127, "weight")?;
                    }
                    if !s.grey && b.flag()? {
                        for _ in 0..4 {
                            b.se_in(-128, 127, "weight")?;
                        }
                    }
                }
            }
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
        let mut data = None;
        if p.cabac {
            let init = if slice_type != 2 { 1 + b.ue_max(2, "context table")? as usize } else { 0 };
            let qp = p.init_qp + b.se_in(-87, 87, "slice QP")?;
            if !(-6 * (s.depth as i32 - 8)..=51).contains(&qp) {
                return Err(format!("slice QP {qp}"));
            }
            if p.filter_control && b.ue_max(2, "filter control")? != 1 {
                b.se_in(-6, 6, "filter offset")?;
                b.se_in(-6, 6, "filter offset")?;
            }
            if lists.iter().zip(refs).any(|(&l, n)| l && n > 16) {
                return Err("more than 16 references".into());
            }
            while b.pos() % 8 != 0 {
                if !b.flag()? {
                    return Err("damaged H.264: bits before the slice data".into());
                }
            }
            let start = h264_check::Start { kind: slice_type, refs, init, qp, first_mb: first_mb as usize };
            data = Some((start, b.pos() / 8));
        }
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
            data,
        })
    }
}

/// Longest time for one picture. A 4K picture of 7 MB takes half a second.
const CHECK_LIMIT: Duration = Duration::from_secs(5);
/// More than the most data of a macroblock with 10-bit samples (3968 bits, clause A.3.1).
const MB_BYTES: usize = 512;

/// Reads every slice of a CABAC picture to its end before a core gets it: see [`h264_check`]. The
/// slices must also agree on what the core is told once for the whole picture.
// TODO(rusty-bends-overhaul): a core never gets a CABAC slice that this did not read to its end.
fn check(sent: &[u8], sps: &[Option<Sps>], pps: &[Option<Pps>], first: &Slice, limit: Duration) -> Result<(), String> {
    let p = pps[first.pps].as_ref().ok_or("missing PPS")?;
    let s = sps[p.sps].as_ref().ok_or("missing SPS")?;
    let rules = Rules {
        width_mbs: s.width_mbs as usize,
        height_mbs: s.height_mbs as usize,
        depth: s.depth,
        grey: s.grey,
        direct_8x8: s.direct_8x8,
        transform_8x8: p.transform_8x8,
        const_intra: p.const_intra,
        until: Instant::now() + limit,
    };
    let all = rules.width_mbs * rules.height_mbs;
    if sent.len() > MB_BYTES * all + 4096 {
        return Err("damaged H.264: more data than a picture can have".into());
    }
    let units = units(sent);
    // Nothing goes to the core that is not part of a unit read below.
    if units.iter().map(|u| 4 + u.len()).sum::<usize>() != sent.len() {
        return Err("damaged H.264: bytes outside of a slice".into());
    }
    let mut next = 0;
    for u in units {
        let h = Slice::read(u, sps, pps)?;
        let same = |h: &Slice| (h.pps, h.idr, h.reference, h.frame_num, h.idr_pic_id, h.poc_lsb, h.delta_poc, h.order_bits, h.marking_bits);
        if same(&h) != same(first) || h.redundant || h.marking != first.marking {
            return Err("damaged H.264: the slices of a picture do not agree".into());
        }
        let (start, at) = h.data.ok_or("slice without CABAC")?;
        if start.first_mb != next {
            return Err("damaged H.264: a slice is missing".into());
        }
        next = h264_check::slice(&payload(&u[1..])?[at..], &rules, &start)?;
    }
    if next != all {
        return Err("damaged H.264: the picture is not complete".into());
    }
    Ok(())
}

/// A picture kept for reference. `F` is the frame memory; tests use a number.
#[derive(Clone, Debug)]
struct Ref<F> {
    frame: F,
    frame_num: u32,
    long: Option<u32>,
    poc: [i32; 2],
}

/// The reference pictures, each in a fixed slot until it is dropped, and the counters that picture
/// order and gaps depend on.
#[derive(Debug)]
struct Dpb<F> {
    slots: [Option<Ref<F>>; SLOTS],
    prev_ref_frame_num: u32,
    prev_frame_num: u32,
    prev_offset: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_reset: bool,
}

impl<F: Clone> Dpb<F> {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            prev_ref_frame_num: 0,
            prev_frame_num: 0,
            prev_offset: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_reset: false,
        }
    }

    fn live(&self) -> impl Iterator<Item = (usize, &Ref<F>)> {
        self.slots.iter().enumerate().filter_map(|(i, r)| r.as_ref().map(|r| (i, r)))
    }

    /// Top and bottom picture order of the current picture (clause 8.2.1).
    fn order(&mut self, s: &Sps, h: &Slice) -> [i32; 2] {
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

    fn pic_num(r: &Ref<F>, current: u32, max: i32) -> i32 {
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

    // TODO(rusty-bends-overhaul): at most `SLOTS` pictures are held, and each keeps its slot.
    fn put(&mut self, r: Ref<F>) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.is_none()) {
            *s = Some(r);
        }
    }

    /// Fills frame numbers that the stream skipped with copies of the last reference.
    fn fill_gap(&mut self, s: &Sps, h: &Slice) {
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

    /// Initial order of the references for P slices, and for list 0 and 1 of B slices
    /// (clause 8.2.4.2), as slot numbers.
    fn lists(&self, frame_num: u32, poc: i32, max: i32) -> [Vec<usize>; 3] {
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

    /// Marks references after a picture (clause 8.2.5) and keeps the picture if it is one. Returns
    /// whether the picture reset the order of everything after it.
    fn finish(&mut self, s: &Sps, h: &Slice, mut poc: [i32; 2], frame: F) -> bool {
        let max = 1i32 << s.frame_num_len;
        let (mut frame_num, mut long, mut reset) = (h.frame_num, None, false);
        if h.idr {
            self.slots = std::array::from_fn(|_| None);
            long = h.marking.long_idr.then_some(0);
        } else if let Some(ops) = h.marking.adaptive.as_ref().filter(|_| h.reference) {
            for &(op, x, y) in ops {
                let short = |r: &Ref<F>| {
                    r.long.is_none() && Self::pic_num(r, h.frame_num, max) == h.frame_num as i32 - (x as i32).wrapping_add(1)
                };
                let drop_long = |d: &mut Self, n: u32| {
                    d.slots.iter_mut().filter(|r| r.as_ref().is_some_and(|r| r.long == Some(n))).for_each(|r| *r = None);
                };
                match op {
                    1 => self.slots.iter_mut().filter(|r| r.as_ref().is_some_and(short)).for_each(|r| *r = None),
                    2 => drop_long(self, x),
                    3 => {
                        let found = self.live().find(|(_, r)| short(r)).map(|(i, _)| i);
                        if let Some(i) = found {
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
        } else if h.reference {
            self.slide(s.max_refs, h.frame_num, max);
        }
        if reset {
            let low = poc[0].min(poc[1]);
            poc = poc.map(|p| p.wrapping_sub(low));
            frame_num = 0;
            (self.prev_poc_msb, self.prev_poc_lsb) = (0, poc[0]);
        }
        self.prev_reset = reset;
        self.prev_frame_num = frame_num;
        if h.reference {
            self.prev_ref_frame_num = frame_num;
            self.slide(SLOTS, frame_num, max);
            if s.max_refs > 0 {
                self.put(Ref { frame, frame_num, long, poc });
            }
        }
        reset
    }
}

/// Pictures with a side up to this were never tried on a card.
const SMALL: u32 = 16;

/// Reads the CABAC pictures of a stream as [`Stream::decode`] does before a core gets them, without a
/// card. Returns how many pictures there are.
pub fn check_h264(packets: &[Vec<u8>]) -> Result<usize, String> {
    check_within(packets, CHECK_LIMIT)
}

pub(super) fn check_within(packets: &[Vec<u8>], limit: Duration) -> Result<usize, String> {
    let mut s = Stream::new();
    let mut n = 0;
    for p in packets {
        let Some((h, slices)) = s.read(p)? else { continue };
        if s.pps[h.pps].as_ref().is_some_and(|p| p.cabac) {
            let sent: Vec<u8> = slices.iter().flat_map(|u| [&[0, 0, 0, 1][..], u].concat()).collect();
            check(&sent, &s.sps, &s.pps, &h, limit).map_err(|e| format!("picture {n}: {e}"))?;
        }
        n += 1;
    }
    Ok(n)
}

/// State of one H.264 stream.
pub(super) struct Stream {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    frames: Option<Frames>,
    dpb: Dpb<Arc<Frame>>,
}

impl Stream {
    pub fn new() -> Self {
        Self { sps: vec![None; 32], pps: vec![None; 256], frames: None, dpb: Dpb::new() }
    }

    /// Reads the parameter sets of one access unit, and returns its first slice header and slices.
    fn read<'a>(&mut self, packet: &'a [u8]) -> Result<Option<(Slice, Vec<&'a [u8]>)>, String> {
        let mut slices: Vec<&[u8]> = Vec::new();
        let mut first: Option<Slice> = None;
        for u in units(packet) {
            match u[0] & 31 {
                7 => {
                    let (id, s) = Sps::read(&mut Bits::new(&u[1..], usize::MAX))?;
                    self.sps[id] = Some(s);
                }
                8 => {
                    let (id, p) = Pps::read(&mut Bits::new(&u[1..], usize::MAX), &self.sps)?;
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

    /// Decodes one access unit.
    pub fn decode(&mut self, host: &mut Host, packet: &[u8]) -> Result<Option<Coded>, String> {
        // Stays until the check below is proven on a card with damaged files.
        refuse_cabac(packet)?;
        let Some((h, slices)) = self.read(packet)? else { return Ok(None) };
        let pps = self.pps[h.pps].clone().ok_or("missing PPS")?;
        let sps = self.sps[pps.sps].clone().ok_or("missing SPS")?;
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
        self.dpb.fill_gap(&sps, &h);
        let poc = self.dpb.order(&sps, &h);
        let out = self.frames.as_mut().unwrap().take(host.mem())?;
        if !h.reference && !host.wanted {
            self.dpb.finish(&sps, &h, poc, out);
            return Ok(None);
        }
        let stream = host.stream(slices.iter().copied())?;
        if pps.cabac {
            // What is read here is the copy that the core gets.
            let sent = &host.sent()[..stream.len()];
            check(sent, &self.sps, &self.pps, &h, CHECK_LIMIT)?;
        }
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
mod tests {
    use super::*;

    #[test]
    fn cabac_streams_are_refused_wherever_the_parameter_set_is() {
        let packet = |pps: &[u8]| [&[0, 0, 0, 1, 0x67, 77, 0, 40, 0, 0, 1, 0x68][..], pps, &[0, 0, 1, 0x65, 0x88, 0x80]].concat();
        // Set number, sequence number, then the flag.
        assert!(refuse_cabac(&packet(&[0b1100_1110])).is_ok());
        assert!(refuse_cabac(&packet(&[0b1110_1110])).unwrap_err().contains("CABAC"));
        assert!(refuse_cabac(&packet(&[0b0010_0101, 0x80])).is_ok());
        assert!(refuse_cabac(&packet(&[0b0010_0110, 0x80])).unwrap_err().contains("CABAC"));
        // Two sets, the second for CABAC, and one that ends too early.
        assert!(refuse_cabac(&[packet(&[0b1100_1110]), packet(&[0b0101_1110])].concat()).is_err());
        assert!(refuse_cabac(&packet(&[0x01])).is_err());
        assert!(refuse_cabac(&[0, 0, 1, 0x65, 1, 2]).is_ok());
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
            data: None,
        }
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
