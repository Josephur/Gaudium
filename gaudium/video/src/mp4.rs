//! Zero-dependency, bounds-checked MP4 / ISOBMFF video demuxer supporting H.264
//! (`avc1`/`avc3` + `avcC`) and HEVC (`hvc1`/`hev1` + `hvcC`).
//!
//! Parses `moov -> trak -> mdia -> (mdhd, hdlr, minf -> stbl -> (stsd, stts, ctts, stss,
//! stsz, stsc, stco/co64))`, extracts parameter sets (`SPS`/`PPS` for H.264, `VPS`/`SPS`/`PPS`
//! for HEVC), and converts length-prefixed samples into Annex-B (`00 00 00 01`) bitstreams for
//! hardware or software decode.

use std::fmt;

use crate::MediaCodec;

pub(super) const MAX_SAMPLE_COUNT: usize = 2_000_000;
/// Most bytes of parameter sets of a track: they go in front of every key frame.
const MAX_PARAMETER_SETS: usize = 64 << 10;
/// How far the coded size of a stream may exceed the size its track says, for blocks that are cut
/// off when a picture is shown.
const CODED_SLACK: u32 = 64;
/// The most bytes of one compressed picture, with the parameter sets and start codes in front.
pub const MAX_PACKET: usize = 64 << 20;
pub const ANNEX_B_START_CODE: [u8; 4] = [0x00, 0x00, 0x00, 0x01];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mp4Error {
    TruncatedBox { kind: [u8; 4], offset: usize },
    InvalidBoxSize { kind: [u8; 4], offset: usize, size: u64 },
    NoVideoTrack,
    UnsupportedCodec([u8; 4]),
    /// A Matroska codec name that is not read.
    UnsupportedFormat(String),
    /// What is wrong with a WebM / Matroska file.
    Webm(&'static str),
    MalformedBox(&'static str),
    SampleOutOfBounds { index: usize, offset: usize, size: usize },
    InvalidNalLength { index: usize, remaining: usize, nal_len: usize },
    SampleLimitExceeded(usize),
    /// A sample that would be larger than [`MAX_PACKET`] for the decoder.
    SampleTooLarge(usize),
}

/// Says in a client's words what a video is that the decoder cores do not read.
fn not_read(f: &mut fmt::Formatter<'_>, code: &str) -> fmt::Result {
    let name = match code {
        "av01" | "V_AV1" => "AV1",
        "vp08" | "V_VP8" => "VP8",
        "mp4v" | "V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" => "MPEG-4 Part 2",
        "V_MPEG2" | "mp2v" => "MPEG-2",
        "vvc1" | "vvi1" => "H.266 (VVC)",
        "dvh1" | "dvhe" | "dva1" | "dvav" => "Dolby Vision",
        "encv" => "encrypted",
        "apch" | "apcn" | "apcs" | "apco" | "ap4h" | "ap4x" => "ProRes",
        "jpeg" | "mjpa" | "mjpb" | "V_MJPEG" => "Motion JPEG",
        "s263" | "h263" | "H263" => "H.263",
        "vc-1" | "WVC1" => "VC-1",
        "V_THEORA" => "Theora",
        _ => return write!(f, "the video's format '{code}' is not decoded; send H.264, HEVC or VP9"),
    };
    write!(f, "the video is {name}, which is not decoded; send H.264, HEVC or VP9")
}

impl fmt::Display for Mp4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedBox { kind, offset } => write!(
                f,
                "MP4 truncated '{}' box at byte offset {offset}",
                String::from_utf8_lossy(kind)
            ),
            Self::InvalidBoxSize { kind, offset, size } => write!(
                f,
                "MP4 invalid size {size} for '{}' box at byte offset {offset}",
                String::from_utf8_lossy(kind)
            ),
            Self::NoVideoTrack => write!(f, "the file contains no video track"),
            Self::UnsupportedCodec(cc) => not_read(f, &String::from_utf8_lossy(cc)),
            Self::UnsupportedFormat(id) => not_read(f, id),
            Self::Webm(what) => write!(f, "malformed WebM / Matroska file: {what}"),
            Self::SampleTooLarge(index) => write!(f, "sample {index} has more than {} MiB for one picture", MAX_PACKET >> 20),
            Self::MalformedBox(msg) => write!(f, "malformed MP4 box: {msg}"),
            Self::SampleOutOfBounds {
                index,
                offset,
                size,
            } => write!(
                f,
                "MP4 sample {index} [{offset}..+{size}] exceeds input buffer"
            ),
            Self::InvalidNalLength {
                index,
                remaining,
                nal_len,
            } => write!(
                f,
                "MP4 sample {index} NALU length {nal_len} exceeds remaining {remaining} bytes"
            ),
            Self::SampleLimitExceeded(n) => {
                write!(f, "MP4 sample count {n} exceeds safety limit {MAX_SAMPLE_COUNT}")
            }
        }
    }
}

impl std::error::Error for Mp4Error {}

/// Sample entry descriptor inside an MP4 video track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp4Sample {
    pub offset: usize,
    pub size: usize,
    pub dts_ticks: u64,
    pub pts_ticks: i64,
    pub duration_ticks: u32,
    pub is_keyframe: bool,
}

impl Mp4Sample {
    pub fn pts_ns(&self, timescale: u32) -> Option<i64> {
        if timescale == 0 {
            return None;
        }
        i64::try_from((i128::from(self.pts_ticks) * 1_000_000_000) / i128::from(timescale)).ok()
    }
}

/// Extracted out-of-band codec parameter sets for Annex-B prepending.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Mp4ParameterSets {
    pub nal_length_size: u8,
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
}

/// Demuxed primary H.264 / HEVC video track from an MP4 buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct Mp4VideoTrack {
    pub codec: MediaCodec,
    pub fourcc: [u8; 4],
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration_ticks: u64,
    pub fps: Option<f64>,
    pub params: Mp4ParameterSets,
    pub samples: Vec<Mp4Sample>,
    /// How each decoded picture is turned before it is shown, as an EXIF orientation (1 to 8). A phone
    /// records in the direction of its sensor and writes into the file which way was up.
    pub orientation: u8,
}

impl Mp4VideoTrack {
    /// Extracts sample `index` converted from length-prefixed MP4 format to Annex-B NALUs.
    ///
    /// When `prepend_param_sets` is `true` and the sample is a sync frame (`is_keyframe`),
    /// `VPS` (for HEVC), `SPS`, and `PPS` are prepended with `00 00 00 01` start codes.
    /// Refuses a result above [`MAX_PACKET`] before any memory is taken for it.
    // TODO(rusty-bends-overhaul): the memory taken is the length of the result, at most `MAX_PACKET`.
    pub fn extract_annex_b_sample(
        &self,
        index: usize,
        mp4_bytes: &[u8],
        prepend_param_sets: bool,
    ) -> Result<Vec<u8>, Mp4Error> {
        let too_large = |len: usize| if len > MAX_PACKET { Err(Mp4Error::SampleTooLarge(index)) } else { Ok(len) };
        if self.codec == MediaCodec::Vp9 {
            let sample = self.sample(index, mp4_bytes)?;
            return too_large(sample.len()).map(|_| sample.to_vec());
        }
        let sets = [&self.params.vps, &self.params.sps, &self.params.pps];
        let with_sets = prepend_param_sets && self.samples.get(index).is_some_and(|s| s.is_keyframe);
        let front = || sets.into_iter().flatten().filter(|_| with_sets).map(Vec::as_slice);
        let mut len = 0usize;
        for unit in front().map(Ok).chain(self.units(index, mp4_bytes)?) {
            len = too_large(len.saturating_add(ANNEX_B_START_CODE.len()).saturating_add(unit?.len()))?;
        }
        let mut out = Vec::with_capacity(len);
        for unit in front().map(Ok).chain(self.units(index, mp4_bytes)?) {
            out.extend_from_slice(&ANNEX_B_START_CODE);
            out.extend_from_slice(unit?);
        }
        Ok(out)
    }

    /// The bytes of sample `index`, where they lie in the file.
    pub fn sample<'a>(&self, index: usize, file: &'a [u8]) -> Result<&'a [u8], Mp4Error> {
        let Mp4Sample { offset, size, .. } = *self.samples.get(index).ok_or(Mp4Error::SampleOutOfBounds { index, offset: 0, size: 0 })?;
        let end = offset.checked_add(size);
        end.and_then(|end| file.get(offset..end)).ok_or(Mp4Error::SampleOutOfBounds { index, offset, size })
    }

    /// The NAL units of sample `index`, where they lie in the file.
    pub fn units<'a>(
        &self,
        index: usize,
        mp4_bytes: &'a [u8],
    ) -> Result<impl Iterator<Item = Result<&'a [u8], Mp4Error>>, Mp4Error> {
        let mut raw = self.sample(index, mp4_bytes)?;
        let len_size = usize::from(self.params.nal_length_size);
        if !matches!(len_size, 1 | 2 | 4) {
            return Err(Mp4Error::MalformedBox("invalid NALU length size"));
        }
        Ok(std::iter::from_fn(move || {
            if raw.is_empty() {
                return None;
            }
            let Some((len, rest)) = raw.split_at_checked(len_size) else {
                let remaining = std::mem::take(&mut raw).len();
                return Some(Err(Mp4Error::InvalidNalLength { index, remaining, nal_len: len_size }));
            };
            let nal_len = len.iter().fold(0usize, |n, &b| n << 8 | usize::from(b));
            let Some((unit, rest)) = rest.split_at_checked(nal_len) else {
                raw = &[];
                return Some(Err(Mp4Error::InvalidNalLength { index, remaining: rest.len(), nal_len }));
            };
            raw = rest;
            Some(Ok(unit))
        }))
    }

    /// The size at which the pictures are shown.
    pub fn shown_size(&self) -> (u32, u32) {
        if self.orientation >= 5 { (self.height, self.width) } else { (self.width, self.height) }
    }

    /// The largest coded picture this track may have: what a request may use was decided with the
    /// track's size.
    // TODO(rusty-bends-overhaul): no picture memory is larger than the track's size and the slack.
    pub fn largest_picture(&self) -> (u32, u32) {
        (self.width.saturating_add(CODED_SLACK), self.height.saturating_add(CODED_SLACK))
    }

    /// Refuses a decoded picture that is larger.
    pub fn check_picture(&self, width: u32, height: u32) -> Result<(), String> {
        let most = self.largest_picture();
        if width > most.0 || height > most.1 {
            return Err(format!("the video's pictures are {width}x{height} pixels, its header says {}x{}", self.width, self.height));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BoxSpan<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
}

fn read_u16_be(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn read_u32_be(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_be(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn iter_boxes(data: &[u8], base_offset: usize) -> Result<Vec<BoxSpan<'_>>, Mp4Error> {
    let mut boxes = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let head = data.get(pos..pos.checked_add(8).unwrap_or(usize::MAX));
        let Some(head) = head else {
            return Err(Mp4Error::TruncatedBox {
                kind: [b'?', b'?', b'?', b'?'],
                offset: base_offset + pos,
            });
        };
        let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let kind: [u8; 4] = [head[4], head[5], head[6], head[7]];
        let (hdr_len, box_len) = match size32 {
            0 => (8usize, data.len() - pos),
            1 => {
                let Some(large) = read_u64_be(data, pos + 8) else {
                    return Err(Mp4Error::TruncatedBox {
                        kind,
                        offset: base_offset + pos,
                    });
                };
                if large < 16 {
                    return Err(Mp4Error::InvalidBoxSize {
                        kind,
                        offset: base_offset + pos,
                        size: large,
                    });
                }
                let len = usize::try_from(large).map_err(|_| Mp4Error::InvalidBoxSize {
                    kind,
                    offset: base_offset + pos,
                    size: large,
                })?;
                (16usize, len)
            }
            n if n < 8 => {
                return Err(Mp4Error::InvalidBoxSize {
                    kind,
                    offset: base_offset + pos,
                    size: u64::from(n),
                });
            }
            n => (8usize, n as usize),
        };
        let end = pos.checked_add(box_len).ok_or(Mp4Error::TruncatedBox {
            kind,
            offset: base_offset + pos,
        })?;
        if end > data.len() {
            return Err(Mp4Error::TruncatedBox {
                kind,
                offset: base_offset + pos,
            });
        }
        boxes.push(BoxSpan {
            kind,
            payload: &data[pos + hdr_len..end],
        });
        pos = end;
    }
    Ok(boxes)
}

fn find_box<'a>(boxes: &'a [BoxSpan<'a>], kind: [u8; 4]) -> Option<BoxSpan<'a>> {
    boxes.iter().copied().find(|b| b.kind == kind)
}

/// Demuxes the primary H.264 or HEVC video track from an in-memory MP4 byte buffer.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn demux_mp4_video(mp4_bytes: &[u8]) -> Result<Mp4VideoTrack, Mp4Error> {
    #[cfg(feature = "rattle")]
    return super::container_rattle::demux_mp4(mp4_bytes, || demux_mp4_video_in_rust(mp4_bytes));
    #[cfg(not(feature = "rattle"))]
    demux_mp4_video_in_rust(mp4_bytes)
}

pub(super) fn demux_mp4_video_in_rust(mp4_bytes: &[u8]) -> Result<Mp4VideoTrack, Mp4Error> {
    let top = iter_boxes(mp4_bytes, 0)?;
    let moov = find_box(&top, *b"moov").ok_or(Mp4Error::MalformedBox("missing moov box"))?;
    let moov_children = iter_boxes(moov.payload, 0)?;

    let mut unsupported: Option<[u8; 4]> = None;
    for child in moov_children {
        if child.kind != *b"trak" {
            continue;
        }
        match parse_trak(child.payload, mp4_bytes) {
            Ok(Some(track)) => return Ok(track),
            Ok(None) => continue,
            Err(Mp4Error::UnsupportedCodec(cc)) => {
                unsupported.get_or_insert(cc);
            }
            Err(e) => return Err(e),
        }
    }

    if let Some(cc) = unsupported {
        Err(Mp4Error::UnsupportedCodec(cc))
    } else {
        Err(Mp4Error::NoVideoTrack)
    }
}

fn parse_trak(trak_payload: &[u8], full_file: &[u8]) -> Result<Option<Mp4VideoTrack>, Mp4Error> {
    let trak_children = iter_boxes(trak_payload, 0)?;
    let Some(mdia) = find_box(&trak_children, *b"mdia") else {
        return Ok(None);
    };
    let mdia_children = iter_boxes(mdia.payload, 0)?;

    let hdlr = find_box(&mdia_children, *b"hdlr")
        .ok_or(Mp4Error::MalformedBox("mdia missing hdlr box"))?;
    if hdlr.payload.len() < 12 {
        return Err(Mp4Error::MalformedBox("hdlr box too short"));
    }
    if &hdlr.payload[8..12] != b"vide" {
        return Ok(None);
    }

    let mdhd = find_box(&mdia_children, *b"mdhd")
        .ok_or(Mp4Error::MalformedBox("mdia missing mdhd box"))?;
    let (timescale, duration_ticks) = parse_mdhd(mdhd.payload)?;

    let minf = find_box(&mdia_children, *b"minf")
        .ok_or(Mp4Error::MalformedBox("mdia missing minf box"))?;
    let minf_children = iter_boxes(minf.payload, 0)?;
    let stbl = find_box(&minf_children, *b"stbl")
        .ok_or(Mp4Error::MalformedBox("minf missing stbl box"))?;
    let stbl_children = iter_boxes(stbl.payload, 0)?;

    let stsd = find_box(&stbl_children, *b"stsd")
        .ok_or(Mp4Error::MalformedBox("stbl missing stsd box"))?;
    let (codec, fourcc, width, height, params) = parse_stsd_video(stsd.payload)?;

    let sizes = parse_stsz(
        find_box(&stbl_children, *b"stsz")
            .ok_or(Mp4Error::MalformedBox("stbl missing stsz box"))?
            .payload,
    )?;
    let sample_count = sizes.len();
    // TODO(rusty-bends-overhaul): the samples a track names add up to no more than the file, so that
    // the work on them is bounded by it. (An empty one counts as a byte.)
    let named = sizes.iter().fold(0usize, |n, &s| n.saturating_add(s.max(1)));
    if named > full_file.len() {
        return Err(Mp4Error::MalformedBox("the samples add up to more than the file"));
    }
    let sets = [&params.vps, &params.sps, &params.pps];
    if sets.iter().flat_map(|s| s.iter()).map(Vec::len).sum::<usize>() > MAX_PARAMETER_SETS {
        return Err(Mp4Error::MalformedBox("too many bytes of parameter sets"));
    }

    let stts_deltas = parse_stts(
        find_box(&stbl_children, *b"stts")
            .ok_or(Mp4Error::MalformedBox("stbl missing stts box"))?
            .payload,
        sample_count,
    )?;

    let ctts_offsets = match find_box(&stbl_children, *b"ctts") {
        Some(ctts) => Some(parse_ctts(ctts.payload, sample_count)?),
        None => None,
    };

    let sync_samples = match find_box(&stbl_children, *b"stss") {
        Some(stss) => Some(parse_stss(stss.payload)?),
        None => None,
    };

    let chunk_offsets = if let Some(stco) = find_box(&stbl_children, *b"stco") {
        parse_stco(stco.payload)?
    } else if let Some(co64) = find_box(&stbl_children, *b"co64") {
        parse_co64(co64.payload)?
    } else {
        return Err(Mp4Error::MalformedBox("stbl missing stco/co64 box"));
    };

    let stsc = parse_stsc(
        find_box(&stbl_children, *b"stsc")
            .ok_or(Mp4Error::MalformedBox("stbl missing stsc box"))?
            .payload,
    )?;

    let sample_offsets = compute_sample_offsets(&sizes, &stsc, &chunk_offsets, full_file.len())?;

    let mut samples = Vec::with_capacity(sample_count);
    let mut dts: u64 = 0;
    for i in 0..sample_count {
        let dur = stts_deltas[i];
        let cts_off = ctts_offsets.as_ref().map_or(0i64, |v| v[i]);
        let pts = i64::try_from(dts)
            .map_err(|_| Mp4Error::MalformedBox("DTS overflows i64"))?
            .saturating_add(cts_off);
        let is_keyframe = match &sync_samples {
            None => true,
            Some(sync) => sync.binary_search(&((i as u32) + 1)).is_ok(),
        };
        samples.push(Mp4Sample {
            offset: sample_offsets[i],
            size: sizes[i],
            dts_ticks: dts,
            pts_ticks: pts,
            duration_ticks: dur,
            is_keyframe,
        });
        dts = dts.saturating_add(u64::from(dur));
    }

    let fps = if timescale > 0 && !samples.is_empty() {
        let total_dur = if duration_ticks > 0 { duration_ticks } else { dts };
        (total_dur > 0).then(|| (samples.len() as f64) * (timescale as f64) / (total_dur as f64))
    } else {
        None
    };

    Ok(Some(Mp4VideoTrack {
        codec,
        fourcc,
        width,
        height,
        timescale,
        duration_ticks: if duration_ticks > 0 { duration_ticks } else { dts },
        fps,
        params,
        samples,
        orientation: find_box(&trak_children, *b"tkhd").map_or(1, |b| parse_orientation(b.payload)),
    }))
}

/// The EXIF orientation for the first two columns and rows of a track's matrix: a point (x, y) is shown
/// at (a x + c y, b x + d y). What is not a turn by a multiple of 90 degrees turns nothing.
fn orientation_of([a, b, c, d]: [i32; 4]) -> u8 {
    match (a.signum(), b.signum(), c.signum(), d.signum()) {
        (-1, 0, 0, 1) => 2,
        (-1, 0, 0, -1) => 3,
        (1, 0, 0, -1) => 4,
        (0, 1, 1, 0) => 5,
        (0, 1, -1, 0) => 6,
        (0, -1, -1, 0) => 7,
        (0, -1, 1, 0) => 8,
        _ => 1,
    }
}

/// From the matrix of a track header, in version 0 or 1 of the box. (One that is cut short turns nothing.)
fn parse_orientation(payload: &[u8]) -> u8 {
    let at = if payload.first() == Some(&1) { 52 } else { 40 };
    let cell = |i: usize| read_u32_be(payload, at + 4 * i).map(|v| v as i32);
    match [cell(0), cell(1), cell(3), cell(4)] {
        [Some(a), Some(b), Some(c), Some(d)] => orientation_of([a, b, c, d]),
        _ => 1,
    }
}

fn parse_mdhd(payload: &[u8]) -> Result<(u32, u64), Mp4Error> {
    if payload.len() < 4 {
        return Err(Mp4Error::MalformedBox("mdhd missing version"));
    }
    match payload[0] {
        0 => {
            if payload.len() < 24 {
                return Err(Mp4Error::MalformedBox("mdhd v0 truncated"));
            }
            let timescale = read_u32_be(payload, 12).unwrap();
            let duration = u64::from(read_u32_be(payload, 16).unwrap());
            Ok((timescale, duration))
        }
        1 => {
            if payload.len() < 36 {
                return Err(Mp4Error::MalformedBox("mdhd v1 truncated"));
            }
            let timescale = read_u32_be(payload, 20).unwrap();
            let duration = read_u64_be(payload, 24).unwrap();
            Ok((timescale, duration))
        }
        _ => Err(Mp4Error::MalformedBox("unsupported mdhd version")),
    }
}

fn parse_stsd_video(
    payload: &[u8],
) -> Result<(MediaCodec, [u8; 4], u32, u32, Mp4ParameterSets), Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("stsd truncated"));
    }
    let entry_count = read_u32_be(payload, 4).unwrap();
    if entry_count == 0 {
        return Err(Mp4Error::MalformedBox("stsd has zero entries"));
    }
    let entries = iter_boxes(&payload[8..], 0)?;
    let entry = entries
        .first()
        .ok_or(Mp4Error::MalformedBox("stsd missing entry box"))?;
    let fourcc = entry.kind;
    // VisualSampleEntry has 78 bytes before sub-boxes (payload begins after 8B box header).
    if entry.payload.len() < 78 {
        return Err(Mp4Error::MalformedBox("video sample entry truncated"));
    }
    let width = u32::from(read_u16_be(entry.payload, 24).unwrap());
    let height = u32::from(read_u16_be(entry.payload, 26).unwrap());
    let sub_boxes = iter_boxes(&entry.payload[78..], 0)?;

    match &fourcc {
        b"avc1" | b"avc3" => {
            let avcc = find_box(&sub_boxes, *b"avcC")
                .ok_or(Mp4Error::MalformedBox("avc1/avc3 missing avcC box"))?;
            let params = avc_parameters(avcc.payload)?;
            Ok((MediaCodec::H264, fourcc, width, height, params))
        }
        b"hvc1" | b"hev1" => {
            let hvcc = find_box(&sub_boxes, *b"hvcC")
                .ok_or(Mp4Error::MalformedBox("hvc1/hev1 missing hvcC box"))?;
            let params = hevc_parameters(hvcc.payload)?;
            Ok((MediaCodec::Hevc, fourcc, width, height, params))
        }
        // (what the `vpcC` box says is in every key frame too)
        b"vp09" => Ok((MediaCodec::Vp9, fourcc, width, height, Mp4ParameterSets::default())),
        _ => Err(Mp4Error::UnsupportedCodec(fourcc)),
    }
}

pub(super) fn avc_parameters(b: &[u8]) -> Result<Mp4ParameterSets, Mp4Error> {
    if b.len() < 7 {
        return Err(Mp4Error::MalformedBox("avcC header too short"));
    }
    let nal_length_size = (b[4] & 0x03) + 1;
    let num_sps = usize::from(b[5] & 0x1F);
    let mut pos = 6usize;

    let mut sps = Vec::with_capacity(num_sps);
    for _ in 0..num_sps {
        let len = usize::from(
            read_u16_be(b, pos).ok_or(Mp4Error::MalformedBox("avcC truncated reading SPS len"))?,
        );
        pos += 2;
        let end = pos
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or(Mp4Error::MalformedBox("avcC SPS exceeds box"))?;
        sps.push(b[pos..end].to_vec());
        pos = end;
    }

    let num_pps = usize::from(*b.get(pos).ok_or(Mp4Error::MalformedBox("avcC missing PPS count"))?);
    pos += 1;
    let mut pps = Vec::with_capacity(num_pps);
    for _ in 0..num_pps {
        let len = usize::from(
            read_u16_be(b, pos).ok_or(Mp4Error::MalformedBox("avcC truncated reading PPS len"))?,
        );
        pos += 2;
        let end = pos
            .checked_add(len)
            .filter(|&e| e <= b.len())
            .ok_or(Mp4Error::MalformedBox("avcC PPS exceeds box"))?;
        pps.push(b[pos..end].to_vec());
        pos = end;
    }

    Ok(Mp4ParameterSets {
        nal_length_size,
        vps: Vec::new(),
        sps,
        pps,
    })
}

pub(super) fn hevc_parameters(b: &[u8]) -> Result<Mp4ParameterSets, Mp4Error> {
    if b.len() < 23 {
        return Err(Mp4Error::MalformedBox("hvcC header too short"));
    }
    let nal_length_size = (b[21] & 0x03) + 1;
    let num_arrays = usize::from(b[22]);
    let mut pos = 23usize;

    let mut vps = Vec::new();
    let mut sps = Vec::new();
    let mut pps = Vec::new();

    for _ in 0..num_arrays {
        let nalu_type = *b
            .get(pos)
            .ok_or(Mp4Error::MalformedBox("hvcC truncated array header"))?
            & 0x3F;
        let count = usize::from(
            read_u16_be(b, pos + 1)
                .ok_or(Mp4Error::MalformedBox("hvcC truncated array NALU count"))?,
        );
        pos += 3;
        for _ in 0..count {
            let len = usize::from(
                read_u16_be(b, pos).ok_or(Mp4Error::MalformedBox("hvcC truncated NALU len"))?,
            );
            pos += 2;
            let end = pos
                .checked_add(len)
                .filter(|&e| e <= b.len())
                .ok_or(Mp4Error::MalformedBox("hvcC NALU exceeds box"))?;
            let data = b[pos..end].to_vec();
            match nalu_type {
                32 => vps.push(data),
                33 => sps.push(data),
                34 => pps.push(data),
                _ => {}
            }
            pos = end;
        }
    }

    Ok(Mp4ParameterSets {
        nal_length_size,
        vps,
        sps,
        pps,
    })
}

fn parse_stsz(payload: &[u8]) -> Result<Vec<usize>, Mp4Error> {
    if payload.len() < 12 {
        return Err(Mp4Error::MalformedBox("stsz truncated"));
    }
    let sample_size = read_u32_be(payload, 4).unwrap() as usize;
    let sample_count = read_u32_be(payload, 8).unwrap() as usize;
    if sample_count > MAX_SAMPLE_COUNT {
        return Err(Mp4Error::SampleLimitExceeded(sample_count));
    }
    if sample_size != 0 {
        return Ok(vec![sample_size; sample_count]);
    }
    let needed = 12usize
        .checked_add(sample_count.checked_mul(4).ok_or(Mp4Error::SampleLimitExceeded(sample_count))?)
        .ok_or(Mp4Error::SampleLimitExceeded(sample_count))?;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("stsz table truncated"));
    }
    let mut out = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        out.push(read_u32_be(payload, 12 + i * 4).unwrap() as usize);
    }
    Ok(out)
}

fn parse_stts(payload: &[u8], expected_samples: usize) -> Result<Vec<u32>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("stts truncated"));
    }
    let entry_count = read_u32_be(payload, 4).unwrap() as usize;
    let needed = 8usize
        .checked_add(entry_count.checked_mul(8).ok_or(Mp4Error::MalformedBox("stts overflow"))?)
        .ok_or(Mp4Error::MalformedBox("stts overflow"))?;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("stts table truncated"));
    }
    let mut deltas = Vec::with_capacity(expected_samples);
    for i in 0..entry_count {
        let count = read_u32_be(payload, 8 + i * 8).unwrap() as usize;
        let delta = read_u32_be(payload, 8 + i * 8 + 4).unwrap();
        if deltas.len().saturating_add(count) > MAX_SAMPLE_COUNT {
            return Err(Mp4Error::SampleLimitExceeded(deltas.len().saturating_add(count)));
        }
        deltas.extend(std::iter::repeat_n(delta, count));
    }
    if deltas.len() < expected_samples {
        return Err(Mp4Error::MalformedBox("stts fewer entries than samples"));
    }
    deltas.truncate(expected_samples);
    Ok(deltas)
}

fn parse_ctts(payload: &[u8], expected_samples: usize) -> Result<Vec<i64>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("ctts truncated"));
    }
    let version = payload[0];
    let entry_count = read_u32_be(payload, 4).unwrap() as usize;
    let needed = 8usize
        .checked_add(entry_count.checked_mul(8).ok_or(Mp4Error::MalformedBox("ctts overflow"))?)
        .ok_or(Mp4Error::MalformedBox("ctts overflow"))?;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("ctts table truncated"));
    }
    let mut offsets = Vec::with_capacity(expected_samples);
    for i in 0..entry_count {
        let count = read_u32_be(payload, 8 + i * 8).unwrap() as usize;
        let raw_off = read_u32_be(payload, 8 + i * 8 + 4).unwrap();
        let off = if version == 0 {
            i64::from(raw_off)
        } else {
            i64::from(raw_off as i32)
        };
        if offsets.len().saturating_add(count) > MAX_SAMPLE_COUNT {
            return Err(Mp4Error::SampleLimitExceeded(offsets.len().saturating_add(count)));
        }
        offsets.extend(std::iter::repeat_n(off, count));
    }
    if offsets.len() < expected_samples {
        offsets.resize(expected_samples, 0);
    } else {
        offsets.truncate(expected_samples);
    }
    Ok(offsets)
}

fn parse_stss(payload: &[u8]) -> Result<Vec<u32>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("stss truncated"));
    }
    let entry_count = read_u32_be(payload, 4).unwrap() as usize;
    if entry_count > MAX_SAMPLE_COUNT {
        return Err(Mp4Error::SampleLimitExceeded(entry_count));
    }
    let needed = 8 + entry_count * 4;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("stss table truncated"));
    }
    let mut sync = Vec::with_capacity(entry_count);
    for i in 0..entry_count {
        sync.push(read_u32_be(payload, 8 + i * 4).unwrap());
    }
    Ok(sync)
}

fn parse_stco(payload: &[u8]) -> Result<Vec<u64>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("stco truncated"));
    }
    let count = read_u32_be(payload, 4).unwrap() as usize;
    if count > MAX_SAMPLE_COUNT {
        return Err(Mp4Error::SampleLimitExceeded(count));
    }
    let needed = 8 + count * 4;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("stco table truncated"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(u64::from(read_u32_be(payload, 8 + i * 4).unwrap()));
    }
    Ok(out)
}

fn parse_co64(payload: &[u8]) -> Result<Vec<u64>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("co64 truncated"));
    }
    let count = read_u32_be(payload, 4).unwrap() as usize;
    if count > MAX_SAMPLE_COUNT {
        return Err(Mp4Error::SampleLimitExceeded(count));
    }
    let needed = 8 + count * 8;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("co64 table truncated"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(read_u64_be(payload, 8 + i * 8).unwrap());
    }
    Ok(out)
}

struct StscEntry {
    first_chunk: u32,
    samples_per_chunk: u32,
}

fn parse_stsc(payload: &[u8]) -> Result<Vec<StscEntry>, Mp4Error> {
    if payload.len() < 8 {
        return Err(Mp4Error::MalformedBox("stsc truncated"));
    }
    let count = read_u32_be(payload, 4).unwrap() as usize;
    if count == 0 || count > MAX_SAMPLE_COUNT {
        return Err(Mp4Error::MalformedBox("invalid stsc entry count"));
    }
    let needed = 8 + count * 12;
    if payload.len() < needed {
        return Err(Mp4Error::MalformedBox("stsc table truncated"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 8 + i * 12;
        let first_chunk = read_u32_be(payload, base).unwrap();
        let samples_per_chunk = read_u32_be(payload, base + 4).unwrap();
        if first_chunk == 0 {
            return Err(Mp4Error::MalformedBox("stsc first_chunk must be >= 1"));
        }
        out.push(StscEntry {
            first_chunk,
            samples_per_chunk,
        });
    }
    Ok(out)
}

fn compute_sample_offsets(
    sizes: &[usize],
    stsc: &[StscEntry],
    chunk_offsets: &[u64],
    file_len: usize,
) -> Result<Vec<usize>, Mp4Error> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut sample_idx = 0usize;
    let mut stsc_idx = 0usize;

    for (chunk_zero, &chunk_off_u64) in chunk_offsets.iter().enumerate() {
        if sample_idx >= sizes.len() {
            break;
        }
        let chunk_one = (chunk_zero as u32).saturating_add(1);
        while stsc_idx + 1 < stsc.len() && chunk_one >= stsc[stsc_idx + 1].first_chunk {
            stsc_idx += 1;
        }
        let spc = stsc[stsc_idx].samples_per_chunk as usize;
        let mut cursor = usize::try_from(chunk_off_u64).map_err(|_| Mp4Error::SampleOutOfBounds {
            index: sample_idx,
            offset: usize::MAX,
            size: sizes[sample_idx],
        })?;
        for _ in 0..spc {
            if sample_idx >= sizes.len() {
                break;
            }
            let sz = sizes[sample_idx];
            let end = cursor.checked_add(sz).ok_or(Mp4Error::SampleOutOfBounds {
                index: sample_idx,
                offset: cursor,
                size: sz,
            })?;
            if end > file_len {
                return Err(Mp4Error::SampleOutOfBounds {
                    index: sample_idx,
                    offset: cursor,
                    size: sz,
                });
            }
            out.push(cursor);
            cursor = end;
            sample_idx += 1;
        }
    }

    if sample_idx < sizes.len() {
        return Err(Mp4Error::MalformedBox("chunk table does not cover all samples"));
    }
    Ok(out)
}

#[cfg(any(test, feature = "test-support"))]
#[allow(unused_imports)]
pub(super) mod tests {
    use super::*;
    use gaudium_pictures::image::decode::apply_orientation;
    use gaudium_pictures::image::RgbImage;

    fn mk_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(len as usize);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    fn mk_full_box(kind: &[u8; 4], version: u8, flags: [u8; 3], body: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(4 + body.len());
        payload.push(version);
        payload.extend_from_slice(&flags);
        payload.extend_from_slice(body);
        mk_box(kind, &payload)
    }

    #[cfg(test)]
    fn build_synthetic_mp4(
        is_hevc: bool,
        width: u16,
        height: u16,
        samples_nal: &[&[u8]],
        sync_one_based: Option<&[u32]>,
    ) -> Vec<u8> {
        let sets: [&[u8]; 2] = if is_hevc { [b"\x42\x01\x01", b"\x44\x01\xc1"] } else { [b"\x67\x64\x00\x28", b"\x68\xEE\x3C\x80"] };
        with_sets(sets, is_hevc, width, height, samples_nal, sync_one_based)
    }

    /// `sets`: the sequence and the picture parameters.
    pub(crate) fn with_sets(
        sets: [&[u8]; 2],
        is_hevc: bool,
        width: u16,
        height: u16,
        samples_nal: &[&[u8]],
        sync_one_based: Option<&[u32]>,
    ) -> Vec<u8> {
        with_track_header(&[], sets, is_hevc, width, height, samples_nal, sync_one_based)
    }

    fn with_track_header(
        tkhd: &[u8],
        sets: [&[u8]; 2],
        is_hevc: bool,
        width: u16,
        height: u16,
        samples_nal: &[&[u8]],
        sync_one_based: Option<&[u32]>,
    ) -> Vec<u8> {
        let ftyp = mk_box(b"ftyp", b"isom\x00\x00\x02\x00isom");

        // Prepare sample payloads (4-byte length prefixed) inside mdat.
        let mut mdat_body = Vec::new();
        let mut sample_rel_offsets = Vec::new();
        let mut sample_sizes = Vec::new();
        for nalu in samples_nal {
            sample_rel_offsets.push(mdat_body.len());
            let total = 4 + nalu.len();
            mdat_body.extend_from_slice(&(nalu.len() as u32).to_be_bytes());
            mdat_body.extend_from_slice(nalu);
            sample_sizes.push(total as u32);
        }

        // First compute moov with dummy chunk offset 0, then patch exact mdat offset.
        let make_moov = |chunk_off: u32| -> Vec<u8> {
            let mut mdhd_body = vec![0u8; 20];
            mdhd_body[8..12].copy_from_slice(&90_000u32.to_be_bytes()); // timescale 90kHz
            mdhd_body[12..16].copy_from_slice(&((samples_nal.len() as u32) * 3000).to_be_bytes());
            let mdhd = mk_full_box(b"mdhd", 0, [0; 3], &mdhd_body);

            let mut hdlr_body = vec![0u8; 20];
            hdlr_body[4..8].copy_from_slice(b"vide");
            let hdlr = mk_full_box(b"hdlr", 0, [0; 3], &hdlr_body);

            let codec_box = if is_hevc {
                // Minimal hvcC with VPS (32), SPS (33), PPS (34).
                let mut hvcc = vec![0u8; 23];
                hvcc[0] = 1;
                hvcc[21] = 0x03; // 4-byte NALU lengths
                hvcc[22] = 3; // 3 arrays
                for (typ, nal) in [
                    (32u8, b"\x40\x01\x0c".as_slice()),
                    (33u8, sets[0]),
                    (34u8, sets[1]),
                ] {
                    hvcc.push(typ | 0x80);
                    hvcc.extend_from_slice(&1u16.to_be_bytes());
                    hvcc.extend_from_slice(&(nal.len() as u16).to_be_bytes());
                    hvcc.extend_from_slice(nal);
                }
                let hvcc_box = mk_box(b"hvcC", &hvcc);
                let mut entry = vec![0u8; 78];
                entry[24..26].copy_from_slice(&width.to_be_bytes());
                entry[26..28].copy_from_slice(&height.to_be_bytes());
                entry.extend_from_slice(&hvcc_box);
                mk_box(b"hvc1", &entry)
            } else {
                // Minimal avcC with SPS + PPS.
                let mut avcc = vec![1, 0x64, 0, 0x28, 0xFF, 0xE1];
                let [sps, pps] = sets;
                avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
                avcc.extend_from_slice(sps);
                avcc.push(1);
                avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
                avcc.extend_from_slice(pps);
                let avcc_box = mk_box(b"avcC", &avcc);
                let mut entry = vec![0u8; 78];
                entry[24..26].copy_from_slice(&width.to_be_bytes());
                entry[26..28].copy_from_slice(&height.to_be_bytes());
                entry.extend_from_slice(&avcc_box);
                mk_box(b"avc1", &entry)
            };

            let mut stsd_body = Vec::new();
            stsd_body.extend_from_slice(&1u32.to_be_bytes());
            stsd_body.extend_from_slice(&codec_box);
            let stsd = mk_full_box(b"stsd", 0, [0; 3], &stsd_body);

            let mut stts_body = Vec::new();
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&(samples_nal.len() as u32).to_be_bytes());
            stts_body.extend_from_slice(&3000u32.to_be_bytes()); // 30 fps
            let stts = mk_full_box(b"stts", 0, [0; 3], &stts_body);

            let mut ctts_body = Vec::new();
            ctts_body.extend_from_slice(&1u32.to_be_bytes());
            ctts_body.extend_from_slice(&(samples_nal.len() as u32).to_be_bytes());
            ctts_body.extend_from_slice(&1500u32.to_be_bytes());
            let ctts = mk_full_box(b"ctts", 0, [0; 3], &ctts_body);

            let mut stsc_body = Vec::new();
            stsc_body.extend_from_slice(&1u32.to_be_bytes());
            stsc_body.extend_from_slice(&1u32.to_be_bytes());
            stsc_body.extend_from_slice(&(samples_nal.len() as u32).to_be_bytes());
            stsc_body.extend_from_slice(&1u32.to_be_bytes());
            let stsc = mk_full_box(b"stsc", 0, [0; 3], &stsc_body);

            let mut stsz_body = Vec::new();
            stsz_body.extend_from_slice(&0u32.to_be_bytes());
            stsz_body.extend_from_slice(&(sample_sizes.len() as u32).to_be_bytes());
            for sz in &sample_sizes {
                stsz_body.extend_from_slice(&sz.to_be_bytes());
            }
            let stsz = mk_full_box(b"stsz", 0, [0; 3], &stsz_body);

            let mut stco_body = Vec::new();
            stco_body.extend_from_slice(&1u32.to_be_bytes());
            stco_body.extend_from_slice(&chunk_off.to_be_bytes());
            let stco = mk_full_box(b"stco", 0, [0; 3], &stco_body);

            let mut stbl_payload = Vec::new();
            stbl_payload.extend_from_slice(&stsd);
            stbl_payload.extend_from_slice(&stts);
            stbl_payload.extend_from_slice(&ctts);
            if let Some(sync) = sync_one_based {
                let mut stss_body = Vec::new();
                stss_body.extend_from_slice(&(sync.len() as u32).to_be_bytes());
                for &idx in sync {
                    stss_body.extend_from_slice(&idx.to_be_bytes());
                }
                stbl_payload.extend_from_slice(&mk_full_box(b"stss", 0, [0; 3], &stss_body));
            }
            stbl_payload.extend_from_slice(&stsc);
            stbl_payload.extend_from_slice(&stsz);
            stbl_payload.extend_from_slice(&stco);

            let stbl = mk_box(b"stbl", &stbl_payload);
            let minf = mk_box(b"minf", &stbl);
            let mut mdia_payload = Vec::new();
            mdia_payload.extend_from_slice(&mdhd);
            mdia_payload.extend_from_slice(&hdlr);
            mdia_payload.extend_from_slice(&minf);
            let mdia = mk_box(b"mdia", &mdia_payload);
            let trak = mk_box(b"trak", &[tkhd, &mdia].concat());
            mk_box(b"moov", &trak)
        };

        let dummy_moov = make_moov(0);
        let mdat = mk_box(b"mdat", &mdat_body);
        let chunk_offset = (ftyp.len() + dummy_moov.len() + 8) as u32;
        let moov = make_moov(chunk_offset);
        assert_eq!(moov.len(), dummy_moov.len());

        let mut file = Vec::new();
        file.extend_from_slice(&ftyp);
        file.extend_from_slice(&moov);
        file.extend_from_slice(&mdat);
        let _ = sample_rel_offsets;
        file
    }

    #[test]
    fn demux_h264_mp4_extracts_params_annex_b_and_timestamps() {
        let s0 = b"\x65\x88\x84";
        let s1 = b"\x41\x9A\x24";
        let mp4 = build_synthetic_mp4(false, 1280, 720, &[s0, s1], Some(&[1]));
        let track = demux_mp4_video(&mp4).unwrap();

        assert_eq!(track.codec, MediaCodec::H264);
        assert_eq!(&track.fourcc, b"avc1");
        assert_eq!((track.width, track.height), (1280, 720));
        assert_eq!(track.timescale, 90_000);
        assert!((track.fps.unwrap() - 30.0).abs() < 1e-6);
        assert_eq!(track.params.sps.len(), 1);
        assert_eq!(track.params.pps.len(), 1);
        assert_eq!(track.samples.len(), 2);
        assert!(track.samples[0].is_keyframe);
        assert!(!track.samples[1].is_keyframe);
        assert_eq!(track.samples[0].dts_ticks, 0);
        assert_eq!(track.samples[0].pts_ticks, 1500);
        assert_eq!(track.samples[1].dts_ticks, 3000);
        assert_eq!(track.samples[1].pts_ticks, 4500);

        let annex0 = track.extract_annex_b_sample(0, &mp4, true).unwrap();
        let mut expected0 = Vec::new();
        expected0.extend_from_slice(&ANNEX_B_START_CODE);
        expected0.extend_from_slice(b"\x67\x64\x00\x28");
        expected0.extend_from_slice(&ANNEX_B_START_CODE);
        expected0.extend_from_slice(b"\x68\xEE\x3C\x80");
        expected0.extend_from_slice(&ANNEX_B_START_CODE);
        expected0.extend_from_slice(s0);
        assert_eq!(annex0, expected0);

        let annex1 = track.extract_annex_b_sample(1, &mp4, true).unwrap();
        let mut expected1 = Vec::new();
        expected1.extend_from_slice(&ANNEX_B_START_CODE);
        expected1.extend_from_slice(s1);
        assert_eq!(annex1, expected1);
    }

    #[test]
    fn a_track_header_says_how_the_pictures_are_turned() {
        const ONE: u32 = 1 << 16;
        for (version, before) in [(0, 36), (1, 48)] {
            let mut body = vec![0u8; before];
            for v in [0, ONE, 0, ONE.wrapping_neg(), 0, 0, 1080 << 16, 0, 1 << 30, 1920 << 16, 1080 << 16] {
                body.extend_from_slice(&v.to_be_bytes());
            }
            let file = |body: &[u8]| with_track_header(&mk_full_box(b"tkhd", version, [0, 0, 3], body), [b"\x67", b"\x68"], false, 1920, 1080, &[b"\x65\x88"], None);
            let track = demux_mp4_video(&file(&body)).unwrap();
            assert_eq!((track.orientation, track.shown_size()), (6, (1080, 1920)));
            let track = demux_mp4_video(&file(&body[..before + 8])).unwrap();
            assert_eq!((track.orientation, track.shown_size()), (1, (1920, 1080)));
        }
        // The corners of a picture of 3 x 2, sent where the matrix sends them, are where the photo path puts them.
        let data: Vec<u8> = (0..6).flat_map(|i| [i; 3]).collect();
        for m in [[1, 0, 0, 1], [-1, 0, 0, 1], [-1, 0, 0, -1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0], [0, -1, -1, 0], [0, -1, 1, 0]] {
            let p = apply_orientation(RgbImage { width: 3, height: 2, data: data.clone() }, orientation_of(m));
            let place = |x: i32, y: i32| (m[0] * x + m[2] * y, m[1] * x + m[3] * y);
            let all = || (0..2).flat_map(|y| (0..3).map(move |x| (x, y)));
            let least = all().map(|(x, y)| place(x, y)).fold((9, 9), |a, b| (a.0.min(b.0), a.1.min(b.1)));
            for (x, y) in all() {
                let to = place(x, y);
                let at = (to.1 - least.1) as usize * p.width + (to.0 - least.0) as usize;
                assert_eq!(p.data[3 * at], (3 * y + x) as u8, "{m:?}");
            }
        }
        assert_eq!(orientation_of([1, 1, -1, 1]), 1);
    }

    #[test]
    fn a_sample_that_grows_too_large_is_refused_before_it_is_built() {
        for hevc in [false, true] {
            let mp4 = build_synthetic_mp4(hevc, 64, 64, &[[0x65; 40].as_slice()], None);
            let mut track = demux_mp4_video(&mp4).unwrap();
            let len = |t: &Mp4VideoTrack| t.extract_annex_b_sample(0, &mp4, true).map(|s| s.len());
            let used = len(&track).unwrap();
            // The set fills what is left to the last byte, then one more. (Its memory is never touched.)
            track.params.pps.push(vec![0; MAX_PACKET - used - 4]);
            assert_eq!(len(&track), Ok(MAX_PACKET));
            *track.params.pps.last_mut().unwrap() = vec![0; MAX_PACKET - used - 3];
            assert_eq!(len(&track), Err(Mp4Error::SampleTooLarge(0)));
            assert_eq!(track.extract_annex_b_sample(0, &mp4, false).map(|s| s.len()), Ok(44));
        }
        // Units of no bytes at all: one byte in the file, four for the decoder.
        let file = vec![0; MAX_PACKET / 4 + 1];
        let mut track = demux_mp4_video(&build_synthetic_mp4(false, 64, 64, &[[0x65; 40].as_slice()], None)).unwrap();
        track.params.nal_length_size = 1;
        (track.samples[0].offset, track.samples[0].size) = (0, file.len());
        assert_eq!(track.extract_annex_b_sample(0, &file, false), Err(Mp4Error::SampleTooLarge(0)));
    }

    #[test]
    fn samples_that_overlap_are_refused() {
        // one chunk of 40 samples per entry, every chunk at the same place
        let mp4 = build_synthetic_mp4(false, 64, 64, &[[0x65; 400].as_slice(); 2], None);
        assert!(demux_mp4_video(&mp4).is_ok());
        let sizes = mp4.windows(4).position(|w| w == b"stsz").unwrap() + 12;
        let mut bad = mp4.clone();
        // the first sample takes nearly the whole file, and the second comes on top
        bad[sizes + 4..sizes + 8].copy_from_slice(&(mp4.len() as u32 - 300).to_be_bytes());
        assert_eq!(demux_mp4_video(&bad), Err(Mp4Error::MalformedBox("the samples add up to more than the file")));
        // one size for 2,000,000 samples, without a table
        let mut many = mp4.clone();
        many[sizes - 4..sizes].copy_from_slice(&404u32.to_be_bytes());
        many[sizes..sizes + 4].copy_from_slice(&2_000_000u32.to_be_bytes());
        assert_eq!(demux_mp4_video(&many), Err(Mp4Error::MalformedBox("the samples add up to more than the file")));
    }

    #[test]
    fn a_picture_may_not_exceed_the_track() {
        let track = demux_mp4_video(&build_synthetic_mp4(false, 1920, 1080, &[b"\x65"], None)).unwrap();
        assert!(track.check_picture(1920, 1088).is_ok() && track.check_picture(640, 360).is_ok());
        assert!(track.check_picture(4096, 1088).is_err() && track.check_picture(1920, 4096).is_err());
    }

    #[test]
    fn demux_hevc_mp4_extracts_vps_sps_pps_and_treats_missing_stss_as_all_sync() {
        let s0 = b"\x26\x01\xaf";
        let mp4 = build_synthetic_mp4(true, 1920, 1080, &[s0], None);
        let track = demux_mp4_video(&mp4).unwrap();

        assert_eq!(track.codec, MediaCodec::Hevc);
        assert_eq!(&track.fourcc, b"hvc1");
        assert_eq!((track.width, track.height), (1920, 1080));
        assert_eq!(track.params.vps, vec![b"\x40\x01\x0c".to_vec()]);
        assert_eq!(track.params.sps, vec![b"\x42\x01\x01".to_vec()]);
        assert_eq!(track.params.pps, vec![b"\x44\x01\xc1".to_vec()]);
        assert!(track.samples[0].is_keyframe);

        let annex = track.extract_annex_b_sample(0, &mp4, true).unwrap();
        assert!(annex.starts_with(&ANNEX_B_START_CODE));
        assert!(annex.ends_with(s0));
    }

    #[test]
    fn corrupt_or_truncated_mp4_fails_cleanly_without_panicking() {
        assert!(matches!(
            demux_mp4_video(b"\x00\x00\x00\x20ftyp"),
            Err(Mp4Error::TruncatedBox { .. })
        ));
        assert!(matches!(
            demux_mp4_video(b"\x00\x00\x00\x04ftyp"),
            Err(Mp4Error::InvalidBoxSize { .. })
        ));
        assert!(matches!(
            demux_mp4_video(&mk_box(b"ftyp", b"isom")),
            Err(Mp4Error::MalformedBox(_))
        ));

        // Corrupt sample NALU length inside mdat is rejected gracefully.
        let s0 = b"\x65\x88\x84";
        let mut mp4 = build_synthetic_mp4(false, 640, 480, &[s0], Some(&[1]));
        let track = demux_mp4_video(&mp4).unwrap();
        let off = track.samples[0].offset;
        mp4[off..off + 4].copy_from_slice(&9999u32.to_be_bytes());
        assert!(matches!(
            track.extract_annex_b_sample(0, &mp4, false),
            Err(Mp4Error::InvalidNalLength { .. })
        ));
    }
}
