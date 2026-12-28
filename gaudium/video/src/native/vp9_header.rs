//! The parts of a VP9 packet, and the header of one frame (clauses 6.1, 6.2 and annex B of the VP9
//! bitstream specification).

use super::bits::Bits;

/// Splits a packet into its frames. One without an index is a frame.
// TODO(rusty-bends-overhaul): the frames lie one behind the other inside the packet.
pub(super) fn frames(packet: &[u8]) -> Result<Vec<&[u8]>, String> {
    let Some(&mark) = packet.last() else { return Ok(Vec::new()) };
    let (count, wide) = (usize::from(mark & 7) + 1, usize::from(mark >> 3 & 3) + 1);
    let index = 2 + count * wide;
    if mark >> 5 != 0b110 || packet.len() < index || packet[packet.len() - index] != mark {
        return Ok(vec![packet]);
    }
    let (mut rest, index) = packet.split_at(packet.len() - index);
    let mut out = Vec::with_capacity(count);
    for size in index[1..index.len() - 1].chunks_exact(wide) {
        let size = size.iter().rev().fold(0usize, |n, b| n << 8 | usize::from(*b));
        let (frame, more) = rest.split_at_checked(size).ok_or("a VP9 packet names more bytes than it has")?;
        rest = more;
        if !frame.is_empty() {
            out.push(frame);
        }
    }
    Ok(out)
}

/// Whether the packet starts with a key frame: nothing before it is needed after it.
pub(super) fn starts_with_key(packet: &[u8]) -> bool {
    let first = frames(packet).ok().and_then(|f| f.first().and_then(|f| Some([*f.first()?, *f.get(1)?])));
    // marker 10, two profile bits, one more bit in profile 3, then "show an old frame" and "not a key frame"
    first.is_some_and(|[a, b]| {
        let bits = u16::from_be_bytes([a, b]) << if a >> 4 & 3 == 3 { 5 } else { 4 };
        a >> 6 == 0b10 && bits >> 14 == 0
    })
}

/// How the samples are stored, and what they mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Format {
    pub depth: u32,
    /// The stream's own number for the colour space.
    pub space: u32,
    pub full: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Segment {
    /// Quantizer, loop filter level, reference, skip: a value where the feature is on.
    pub feature: [Option<i32>; 4],
}

/// Parts of the state that the header changes and that stay for the next frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    pub ref_deltas: [i32; 4],
    pub mode_deltas: [i32; 2],
    pub segments: [Segment; 8],
    /// The segments' values stand alone, and are not added to the frame's.
    pub absolute: bool,
    pub format: Format,
}

impl Kept {
    pub fn new() -> Self {
        let format = Format { depth: 8, space: 0, full: false };
        Self { ref_deltas: [1, 0, -1, -1], mode_deltas: [0; 2], segments: [Segment::default(); 8], absolute: false, format }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal: bool,
    pub tree: [u8; 7],
    pub pred: [u8; 3],
}

/// Where a frame that is not a key frame looks: slot and side for each of its three references.
pub(super) type Refs = [(usize, bool); 3];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Key,
    IntraOnly,
    Inter(Refs),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Header {
    pub kind: Kind,
    pub show: bool,
    pub resilient: bool,
    /// The probability sets that go back to their start.
    pub reset: Reset,
    /// The slots that take this frame.
    pub refresh: u8,
    pub width: u32,
    pub height: u32,
    pub high_precision: bool,
    /// Smooth, regular, sharp or bilinear as the stream codes them; 4 when each block chooses.
    pub filter: u32,
    pub save_probs: bool,
    pub adapt: bool,
    pub context: usize,
    pub level: u32,
    pub sharpness: u32,
    pub deltas: bool,
    pub q: u32,
    /// Luma DC, chroma DC, chroma AC.
    pub q_deltas: [i32; 3],
    pub segmentation: Segmentation,
    /// Binary logarithm of the number of tile columns and rows.
    pub tiles: (u32, u32),
    /// Bytes of this header, and of the compressed one behind it.
    pub len: usize,
    pub compressed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reset {
    None,
    Set(usize),
    All,
}

impl Header {
    pub fn intra(&self) -> bool {
        !matches!(self.kind, Kind::Inter(_))
    }

    pub fn lossless(&self) -> bool {
        self.q == 0 && self.q_deltas == [0; 3]
    }

    /// Superblocks of 64 samples.
    pub fn superblocks(&self) -> (u32, u32) {
        (self.width.div_ceil(64), self.height.div_ceil(64))
    }

    /// Sizes of the tile columns and rows in superblocks (some may be empty in a small picture).
    pub fn tile_sizes(&self) -> (Vec<u32>, Vec<u32>) {
        let sizes = |n: u32, log: u32| (0..1u32 << log).map(|i| ((i + 1) * n >> log) - (i * n >> log)).collect();
        let (w, h) = self.superblocks();
        (sizes(w, self.tiles.0), sizes(h, self.tiles.1))
    }
}

/// A frame as its header describes it.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Frame {
    /// Show what is in a slot.
    Again(usize),
    Coded(Header),
}

fn signed(b: &mut Bits, n: u32) -> Result<i32, String> {
    let v = b.u(n)? as i32;
    Ok(if b.flag()? { -v } else { v })
}

fn sync(b: &mut Bits) -> Result<(), String> {
    match b.u(24)? {
        0x49_8342 => Ok(()),
        _ => Err("a VP9 frame without its start code".into()),
    }
}

fn format(b: &mut Bits, profile: u32) -> Result<Format, String> {
    let depth = if profile >= 2 { 10 + 2 * u32::from(b.flag()?) } else { 8 };
    let space = b.u(3)?;
    let full = space == 7 || b.flag()?;
    if profile & 1 == 1 {
        return Err("VP9 with 4:2:2, 4:4:0 or 4:4:4 colour is not supported, only 4:2:0".into());
    }
    if space == 7 {
        return Err("a VP9 frame in RGB without the profile for it".into());
    }
    if depth == 12 {
        return Err("VP9 with 12-bit samples is not supported, only 8 and 10".into());
    }
    Ok(Format { depth, space, full })
}

fn size(b: &mut Bits) -> Result<(u32, u32), String> {
    Ok((b.u(16)? + 1, b.u(16)? + 1))
}

/// The size to show at is a hint and is not used.
fn render_size(b: &mut Bits) -> Result<(), String> {
    if b.flag()? {
        b.skip(32)?;
    }
    Ok(())
}

/// Reads the header of `frame`. `slot` gives the size of the picture in a slot, when there is one.
pub(super) fn read(frame: &[u8], kept: &mut Kept, slot: impl Fn(usize) -> Option<(u32, u32)>) -> Result<Frame, String> {
    // (long enough for the longest header: segments take the most)
    let mut b = Bits::plain(&frame[..frame.len().min(512)]);
    if b.u(2)? != 2 {
        return Err("not a VP9 frame".into());
    }
    let profile = u32::from(b.flag()?) + 2 * u32::from(b.flag()?);
    if profile == 3 && b.flag()? {
        return Err("a VP9 frame of an unknown profile".into());
    }
    if b.flag()? {
        return Ok(Frame::Again(b.u(3)? as usize));
    }
    let key = !b.flag()?;
    let show = b.flag()?;
    let resilient = b.flag()?;
    let (mut reset, mut refresh, mut high_precision, mut filter) = (Reset::None, 0xff, false, 0);
    let kind;
    let (width, height);
    if key {
        sync(&mut b)?;
        kept.format = format(&mut b, profile)?;
        (width, height) = size(&mut b)?;
        render_size(&mut b)?;
        kind = Kind::Key;
    } else {
        let intra = !show && b.flag()?;
        if !resilient {
            reset = match b.u(2)? {
                2 => Reset::Set(0),
                3 => Reset::All,
                _ => Reset::None,
            };
        }
        if intra {
            sync(&mut b)?;
            kept.format = if profile > 0 { format(&mut b, profile)? } else { Format { depth: 8, space: 1, full: kept.format.full } };
            refresh = b.u(8)? as u8;
            (width, height) = size(&mut b)?;
            render_size(&mut b)?;
            kind = Kind::IntraOnly;
        } else {
            refresh = b.u(8)? as u8;
            let mut refs = [(0, false); 3];
            for r in &mut refs {
                *r = (b.u(3)? as usize, b.flag()?);
            }
            let mut found = None;
            for (i, _) in refs {
                if b.flag()? {
                    found = Some(slot(i).ok_or("a VP9 frame refers to one that is not there")?);
                    break;
                }
            }
            (width, height) = match found {
                Some(s) => s,
                None => size(&mut b)?,
            };
            render_size(&mut b)?;
            high_precision = b.flag()?;
            filter = if b.flag()? { 4 } else { b.u(2)? };
            kind = Kind::Inter(refs);
        }
    }
    let (save_probs, adapt) = if resilient { (false, false) } else { (b.flag()?, !b.flag()?) };
    let context = b.u(2)? as usize;
    let intra = !matches!(kind, Kind::Inter(_));
    if key || resilient {
        reset = Reset::All;
    }
    // Only a frame that needs nothing from before puts anything back, and it then uses the first set.
    let fresh = intra || resilient;
    let (reset, context) = match reset {
        _ if !fresh => (Reset::None, context),
        Reset::Set(_) => (Reset::Set(context), 0),
        r => (r, 0),
    };
    if fresh {
        *kept = Kept { format: kept.format, ..Kept::new() };
    }
    let level = b.u(6)?;
    let sharpness = b.u(3)?;
    let deltas = b.flag()?;
    if deltas && b.flag()? {
        for d in kept.ref_deltas.iter_mut().chain(&mut kept.mode_deltas) {
            if b.flag()? {
                *d = signed(&mut b, 6)?;
            }
        }
    }
    let q = b.u(8)?;
    let mut q_deltas = [0; 3];
    for d in &mut q_deltas {
        if b.flag()? {
            *d = signed(&mut b, 4)?;
        }
    }
    let segmentation = segmentation(&mut b, kept)?;
    let sb = width.div_ceil(64);
    let mut cols = (0..).find(|l| 64 << l >= sb).unwrap_or(0);
    let most = (1..).find(|l| sb >> l < 4).unwrap_or(1) - 1;
    while cols < most && b.flag()? {
        cols += 1;
    }
    let rows = if b.flag()? { 1 + u32::from(b.flag()?) } else { 0 };
    let compressed = b.u(16)? as usize;
    let len = b.pos().div_ceil(8);
    if compressed == 0 || frame.len() <= len + compressed {
        return Err("a VP9 frame that ends early".into());
    }
    Ok(Frame::Coded(Header {
        kind,
        show,
        resilient,
        reset,
        refresh,
        width,
        height,
        high_precision,
        filter,
        save_probs,
        adapt,
        context,
        level,
        sharpness,
        deltas,
        q,
        q_deltas,
        segmentation,
        tiles: (cols, rows),
        len,
        compressed,
    }))
}

fn segmentation(b: &mut Bits, kept: &mut Kept) -> Result<Segmentation, String> {
    let mut s = Segmentation { enabled: b.flag()?, tree: [255; 7], pred: [255; 3], ..Default::default() };
    if !s.enabled {
        return Ok(s);
    }
    s.update_map = b.flag()?;
    let prob = |b: &mut Bits| Ok::<_, String>(if b.flag()? { b.u(8)? as u8 } else { 255 });
    if s.update_map {
        for p in &mut s.tree {
            *p = prob(b)?;
        }
        s.temporal = b.flag()?;
        if s.temporal {
            for p in &mut s.pred {
                *p = prob(b)?;
            }
        }
    }
    if b.flag()? {
        kept.absolute = b.flag()?;
        for seg in &mut kept.segments {
            for (f, (bits, sign)) in seg.feature.iter_mut().zip([(8, true), (6, true), (2, false), (0, false)]) {
                *f = match (b.flag()?, sign) {
                    (false, _) => None,
                    (true, true) => Some(signed(b, bits)?),
                    (true, false) => Some(b.u(bits)? as i32),
                };
            }
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits written as text: single digits are bits, `v:n` is a number of n bits.
    pub fn bits(s: &str) -> Vec<u8> {
        let mut all = Vec::new();
        for t in s.split_whitespace() {
            match t.split_once(':') {
                Some((v, n)) => {
                    let (v, n): (u32, u32) = (v.parse().unwrap(), n.parse().unwrap());
                    all.extend((0..n).rev().map(|i| v >> i & 1 == 1));
                }
                None => all.extend(t.bytes().map(|b| b == b'1')),
            }
        }
        all.chunks(8).map(|c| c.iter().enumerate().fold(0, |v, (i, b)| v | u8::from(*b) << (7 - i))).collect()
    }

    /// 640x360, no filter deltas sent, quantizer 60, no segments, one tile.
    const KEY: &str = "10 00 0 0 1 0 73:8 131:8 66:8 2:3 0 639:16 359:16 0 1 0 1:2 12:6 3:3 1 0 60:8 0 0 0 0 0 0 9:16";

    fn key() -> Vec<u8> {
        let mut f = bits(KEY);
        f.resize(f.len() + 20, 0x55);
        f
    }

    #[test]
    fn a_key_frame_header_is_read() {
        let mut kept = Kept::new();
        kept.ref_deltas = [9; 4];
        let Frame::Coded(h) = read(&key(), &mut kept, |_| None).unwrap() else { panic!() };
        assert_eq!((h.kind.clone(), h.show, h.width, h.height), (Kind::Key, true, 640, 360));
        assert_eq!((h.reset, h.context, h.refresh, h.save_probs, h.adapt), (Reset::All, 0, 0xff, true, true));
        assert_eq!((h.level, h.sharpness, h.deltas, h.q, h.tiles), (12, 3, true, 60, (0, 0)));
        assert_eq!((h.len, h.compressed), (bits(KEY).len(), 9));
        assert_eq!(kept.ref_deltas, [1, 0, -1, -1]);
        assert_eq!(kept.format, Format { depth: 8, space: 2, full: false });
        // cut off, or damaged at any place: an error or a header, never a panic
        for n in 0..key().len() {
            assert_eq!(read(&key()[..n], &mut kept, |_| None).is_ok(), n > h.len + 9);
            for v in [0, 0x40, 0xff] {
                let mut f = key();
                f[n] = v;
                let _ = read(&f, &mut Kept::new(), |_| Some((64, 64)));
            }
        }
    }

    #[test]
    fn a_later_frame_takes_its_size_from_a_reference_and_keeps_the_segments() {
        let mut kept = Kept::new();
        let segments = "1 1 1 200:8 0 0 0 0 0 0 1 0 1 9:8 0 1 1".to_string()
            + " 1 20:8 1 1 5:6 0 1 2:2 1"
            + &" 0 0 0 0".repeat(7);
        let f = |seg: &str| {
            let mut f = bits(&format!("10 00 0 1 1 0 0:2 5:8 1:3 0 2:3 1 0:3 0 0 1 0 1 1 1 0 2:2 9:6 0:3 0 60:8 1 3:4 1 0 0 {seg} 0 0 9:16"));
            f.resize(f.len() + 20, 0);
            f
        };
        let slot = |i| (i == 2).then_some((1920, 1080));
        let Frame::Coded(h) = read(&f(&segments), &mut kept, slot).unwrap() else { panic!() };
        assert_eq!(h.kind, Kind::Inter([(1, false), (2, true), (0, false)]));
        assert_eq!((h.width, h.height, h.refresh, h.high_precision, h.filter, h.context), (1920, 1080, 5, true, 4, 2));
        assert_eq!((h.q_deltas, h.reset), ([-3, 0, 0], Reset::None));
        let s = &h.segmentation;
        assert_eq!((s.tree, s.temporal, s.pred), ([200, 255, 255, 255, 255, 255, 255], true, [255, 9, 255]));
        assert_eq!(kept.segments[0].feature, [Some(-20), Some(5), Some(2), Some(0)]);
        assert!(kept.absolute);
        let before = kept.clone();
        read(&f("1 0 0"), &mut kept, slot).unwrap();
        assert_eq!(kept, before);
        assert!(read(&f("0"), &mut kept, |_| None).is_err(), "the reference is not there");
    }

    #[test]
    fn tiles_cover_the_picture() {
        let Frame::Coded(mut h) = read(&key(), &mut Kept::new(), |_| None).unwrap() else { panic!() };
        (h.width, h.height, h.tiles) = (1920, 1080, (2, 1));
        assert_eq!(h.tile_sizes(), (vec![7, 8, 7, 8], vec![8, 9]));
    }

    #[test]
    fn packets_split_into_their_frames() {
        assert_eq!(frames(&[0x82, 1, 2]).unwrap(), [&[0x82, 1, 2][..]]);
        let two = [0x82, 1, 2, 0x86, 9, 0b110_01_001, 3, 0, 2, 0, 0b110_01_001];
        assert_eq!(frames(&two).unwrap(), [&[0x82, 1, 2][..], &[0x86, 9]]);
        let mut long = two;
        long[6] = 6;
        assert!(frames(&long).is_err());
        assert!(starts_with_key(&key()));
        assert!(!starts_with_key(&[0x86, 0]) && !starts_with_key(&[0x88, 0]) && !starts_with_key(&[]));
    }

    #[test]
    fn what_the_decoder_cannot_do_is_named() {
        let of = |s: &str| read(&bits(s), &mut Kept::new(), |_| None).unwrap_err();
        assert!(of("10 10 0 0 1 0 73:8 131:8 66:8 2:3 0 1 1 0").contains("4:4:4"));
        assert!(of("10 01 0 0 1 0 73:8 131:8 66:8 1 2:3 0").contains("12-bit"));
        assert!(of("01 00").contains("not a VP9 frame"));
    }
}
