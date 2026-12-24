//! The header of a slice segment in HEVC (ITU-T H.265, clauses 7.3.6 and 7.4.7), as far as the decoder
//! cores read it themselves.

use super::hevc_filter::Rules as Filter;
use super::hevc_motion::Weight;
use crate::media::native::bits::Bits;
use crate::media::native::hevc::{Pps, Sets, Slice, Sps};

/// Room for a header: a start for every row of every column of tiles, 32 bits each.
pub(in crate::media) const MOST: usize = 128 << 10;

/// Explicit weights (clause 7.4.7.3).
pub(in crate::media) struct Weights {
    /// Denominators of luma and chroma, as powers of two.
    pub log: [u32; 2],
    /// By list, reference and plane.
    pub of: [Vec<[Weight; 3]>; 2],
}

/// What all segments of a slice share.
pub(in crate::media) struct Header {
    pub start: Slice,
    pub temporal: bool,
    pub sao: [bool; 2],
    /// References of list 0 and list 1.
    pub refs: [usize; 2],
    /// Places in the first lists, where the slice sends an order of its own.
    pub order: [Option<Vec<usize>>; 2],
    /// Blocks with two references have no difference for the second vector.
    pub one_difference: bool,
    /// Which table of start values the contexts take: 0 for I, 1 and 2 for the others.
    pub contexts: usize,
    /// List and number of the picture that vectors are taken from.
    pub collocated: [usize; 2],
    pub weights: Option<Weights>,
    pub candidates: usize,
    pub qp: i32,
    pub chroma_qp: [i32; 2],
    pub filter: Filter,
}

/// One segment.
pub(in crate::media) struct Segment {
    /// Number of its first coding tree block, in rows over the picture.
    pub first: usize,
    /// `None` when it goes on with the slice before.
    pub header: Option<Header>,
    /// Where its data begin.
    pub data: usize,
}

fn index_bits(n: usize) -> u32 {
    n.next_power_of_two().trailing_zeros()
}

/// Reads the header at the start of a payload. `start`: the two bytes of the unit header.
pub(in crate::media) fn read(payload: &[u8], start: [u8; 2], sets: &Sets) -> Result<Segment, String> {
    let b = &mut Bits::plain(&payload[..payload.len().min(MOST)]);
    let first = b.flag()?;
    if (16..=23).contains(&(start[0] >> 1 & 63)) {
        b.skip(1)?;
    }
    let id = b.ue_max(63, "PPS number")? as usize;
    let (p, s) = sets.of(id)?;
    let (w, h) = s.ctbs();
    let mut segment = Segment { first: 0, header: None, data: 0 };
    let mut dependent = false;
    if !first {
        dependent = p.dependent && b.flag()?;
        segment.first = b.u(index_bits((w * h) as usize))? as usize;
    }
    if !dependent {
        segment.header = Some(header(b, start, id, p, s)?);
    }
    if p.tiles != crate::media::native::hevc::Tiles::One || p.entropy_sync {
        // Where the parts begin is known from reading the ones before.
        let n = b.ue_max(20 * h, "slice parts")?;
        if n > 0 {
            let bits = 1 + b.ue_max(31, "slice parts")?;
            b.skip(n * bits)?;
        }
    }
    if p.header_extension {
        let n = b.ue_max(256, "header extension")?;
        b.skip(8 * n)?;
    }
    if !b.flag()? {
        return Err("damaged HEVC: a slice header does not end where it should".into());
    }
    segment.data = b.pos().div_ceil(8);
    Ok(segment)
}

fn header(b: &mut Bits, unit: [u8; 2], id: usize, p: &Pps, s: &Sps) -> Result<Header, String> {
    let start = Slice::read(b, unit, id, p, s)?;
    let kind = start.predicts;
    let temporal = !start.idr() && s.temporal_mvp && b.flag()?;
    let sao = if s.sao { [b.flag()?, b.flag()?] } else { [false; 2] };
    let mut h = Header {
        temporal,
        sao,
        refs: [0; 2],
        order: [None, None],
        one_difference: false,
        contexts: 0,
        collocated: [0; 2],
        weights: None,
        candidates: 1,
        qp: 0,
        chroma_qp: p.chroma_qp,
        filter: Filter { off: p.filter_off, beta_tc: p.beta_tc, across: p.filter_slice_edges, first: 0, chroma_qp: p.chroma_qp },
        start,
    };
    if kind != 2 {
        let two = kind == 0;
        h.refs = p.refs.map(|r| r as usize);
        if b.flag()? {
            h.refs[0] = 1 + b.ue_max(14, "references")? as usize;
            if two {
                h.refs[1] = 1 + b.ue_max(14, "references")? as usize;
            }
        }
        if !two {
            h.refs[1] = 0;
        }
        let near = h.start.set.before.iter().chain(&h.start.set.after).filter(|r| r.1).count();
        let all = near + h.start.long.iter().filter(|r| r.2).count();
        if p.list_change && all > 1 {
            for l in 0..if two { 2 } else { 1 } {
                if b.flag()? {
                    let places = (0..h.refs[l]).map(|_| Ok(b.u(index_bits(all))? as usize)).collect::<Result<Vec<_>, String>>()?;
                    if places.iter().any(|&i| i >= all) {
                        return Err("damaged HEVC: a reference list names a missing picture".into());
                    }
                    h.order[l] = Some(places);
                }
            }
        }
        h.one_difference = two && b.flag()?;
        let other = p.cabac_init && b.flag()?;
        h.contexts = if two != other { 2 } else { 1 };
        if h.temporal {
            let list = usize::from(two && !b.flag()?);
            let number = if h.refs[list] > 1 { b.ue_max(h.refs[list] as u32 - 1, "collocated picture")? } else { 0 };
            h.collocated = [list, number as usize];
        }
        if if two { p.weight_bipred } else { p.weight_pred } {
            h.weights = Some(weights(b, h.refs)?);
        }
        h.candidates = 5 - b.ue_max(4, "merge candidates")? as usize;
    }
    let least = -6 * (s.depth[0] as i32 - 8);
    h.qp = p.init_qp + b.se_in(-128, 128, "slice QP")?;
    if !(least..=51).contains(&h.qp) {
        return Err(format!("slice QP {} is out of range", h.qp));
    }
    if p.slice_chroma_qp {
        for q in &mut h.chroma_qp {
            *q += b.se_in(-12, 12, "chroma QP offset")?;
        }
    }
    if p.filter_override && b.flag()? {
        h.filter.off = b.flag()?;
        if !h.filter.off {
            h.filter.beta_tc = [b.se_in(-6, 6, "filter offset")?, b.se_in(-6, 6, "filter offset")?];
        }
    }
    if p.filter_slice_edges && (h.sao != [false; 2] || !h.filter.off) {
        h.filter.across = b.flag()?;
    }
    Ok(h)
}

fn weights(b: &mut Bits, refs: [usize; 2]) -> Result<Weights, String> {
    let luma = b.ue_max(7, "weight denominator")?;
    let chroma = luma as i32 + b.se_in(-7, 7, "weight denominator")?;
    if !(0..=7).contains(&chroma) {
        return Err("weight denominator is out of range".into());
    }
    let one = |weight| Weight { weight, offset: 0 };
    let mut out = Weights { log: [luma, chroma as u32], of: [Vec::new(), Vec::new()] };
    for (list, n) in out.of.iter_mut().zip(refs) {
        let mut flags = |n: usize| (0..n).map(|_| b.flag()).collect::<Result<Vec<_>, String>>();
        let (has_luma, has_chroma) = (flags(n)?, flags(n)?);
        for i in 0..n {
            let mut w = [one(1 << luma), one(1 << chroma), one(1 << chroma)];
            if has_luma[i] {
                w[0].weight += b.se_in(-128, 127, "weight")?;
                w[0].offset = b.se_in(-128, 127, "weight offset")?;
            }
            if has_chroma[i] {
                for w in &mut w[1..] {
                    w.weight += b.se_in(-128, 127, "weight")?;
                    let d = b.se_in(-512, 511, "weight offset")?;
                    w.offset = (128 + d - ((128 * w.weight) >> chroma)).clamp(-128, 127);
                }
            }
            list.push(w);
        }
    }
    Ok(out)
}
