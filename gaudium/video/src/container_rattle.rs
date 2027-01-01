//! Thin dual-mode (`gaudium_both::both::run`) bridge between `gaudium_video` and the proved
//! `#![never_panics]` Rattle video container parsers (`gaudium_rattle::video`).
//!
//! All hooks target server-side / pre-grant / no-card subprocess container sniffing and demuxing
//! where Rattle remains open; post-grant per-frame card decode (`extract_annex_b_sample`) stays
//! untouched. The damage mark of units is asked on both sides of the grant, and behind it Rust answers.

use std::path::PathBuf;

use gaudium_both::both::{self, Part, Same, SameBits};
use crate::mp4::{Mp4Error, Mp4ParameterSets, Mp4Sample, Mp4VideoTrack};
use crate::MediaCodec;
use gaudium_rattle::video as rv;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SameU32(u32);

impl SameBits for SameU32 {
    fn same_bits(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

#[derive(Clone, PartialEq, Eq)]
struct SamePathBuf(PathBuf);

impl SameBits for SamePathBuf {
    fn same_bits(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

struct TrackOut(Mp4VideoTrack);

impl SameBits for TrackOut {
    fn same_bits(&self, other: &Self) -> bool {
        let (a, b) = (&self.0, &other.0);
        a.codec == b.codec
            && a.fourcc == b.fourcc
            && a.width == b.width
            && a.height == b.height
            && a.timescale == b.timescale
            && a.duration_ticks == b.duration_ticks
            && a.fps.map(f64::to_bits) == b.fps.map(f64::to_bits)
            && a.params == b.params
            && a.samples == b.samples
            && a.orientation == b.orientation
    }
}

#[track_caller]
pub(super) fn control_beside(card: &str, rust: impl Fn() -> Option<PathBuf>) -> Option<PathBuf> {
    both::run(
        Part::VideoContainer,
        card.len(),
        || rust().map(SamePathBuf),
        || {
            let (pref, digits) = rv::probe::control_beside(card.as_bytes())?;
            let prefix = card.get(..pref)?;
            let num = card.get(pref..pref + digits)?;
            Some(SamePathBuf(PathBuf::from(format!("{prefix}_controlD{num}"))))
        },
    )
    .map(|p| p.0)
}

#[track_caller]
pub(super) fn control_number(file_name: &str, rust: impl Fn() -> Option<u32>) -> Option<u32> {
    both::run(
        Part::VideoContainer,
        file_name.len(),
        || rust().map(SameU32),
        || rv::probe::control_number(file_name.as_bytes()).map(SameU32),
    )
    .map(|n| n.0)
}

#[track_caller]
pub(super) fn parse_card_index(s: &str, rust: impl Fn() -> Option<u32>) -> Option<u32> {
    both::run(
        Part::VideoContainer,
        s.len(),
        || rust().map(SameU32),
        || rv::probe::parse_card_index(s.as_bytes()).map(SameU32),
    )
    .map(|n| n.0)
}

/// As `both::run`, but behind the close Rust answers at once: the way to a core asks for every packet, and
/// `both::run` would take a lock there to count the call.
#[track_caller]
fn ask_mark(bytes: usize, rust: impl Fn() -> bool, rattle: impl Fn() -> bool) -> bool {
    if both::closed() {
        return rust();
    }
    both::run(Part::VideoContainer, bytes, || Same(rust()), || Same(rattle())).0
}

#[track_caller]
pub(super) fn unit_marked(unit: &[u8], rust: impl Fn() -> bool) -> bool {
    ask_mark(unit.len(), rust, || rv::units::unit_marked(unit))
}

#[track_caller]
pub(super) fn packet_marked(packet: &[u8], rust: impl Fn() -> bool) -> bool {
    ask_mark(packet.len(), rust, || rv::units::packet_marked(packet))
}

#[track_caller]
pub(super) fn demux_mp4(
    file: &[u8],
    rust: impl Fn() -> Result<Mp4VideoTrack, Mp4Error>,
) -> Result<Mp4VideoTrack, Mp4Error> {
    both::run(
        Part::VideoContainer,
        file.len(),
        || rust().map(TrackOut),
        || demux_mp4_in_rattle(file).map(TrackOut),
    )
    .map(|t| t.0)
}

#[track_caller]
pub(super) fn demux_webm(
    file: &[u8],
    rust: impl Fn() -> Result<Mp4VideoTrack, Mp4Error>,
) -> Result<Mp4VideoTrack, Mp4Error> {
    both::run(
        Part::VideoContainer,
        file.len(),
        || rust().map(TrackOut),
        || demux_webm_in_rattle(file).map(TrackOut),
    )
    .map(|t| t.0)
}

pub(super) fn demux_mp4_in_rattle(file: &[u8]) -> Result<Mp4VideoTrack, Mp4Error> {
    let mut track = rv::mp4::demux_with(file, |info, params, samples| build_track(file, info, params, samples))
        .map_err(|info| map_error(file, &info))??;
    track.fps = if track.timescale > 0 && !track.samples.is_empty() && track.duration_ticks > 0 {
        Some((track.samples.len() as f64) * (track.timescale as f64) / (track.duration_ticks as f64))
    } else {
        None
    };
    Ok(track)
}

pub(super) fn demux_webm_in_rattle(file: &[u8]) -> Result<Mp4VideoTrack, Mp4Error> {
    let mut track = rv::webm::demux_with(file, |info, params, samples| build_track(file, info, params, samples))
        .map_err(|info| map_error(file, &info))??;
    let (first, last) = track
        .samples
        .iter()
        .fold((i64::MAX, 0i64), |(a, b), s| (a.min(s.pts_ticks), b.max(s.pts_ticks)));
    let span = u64::try_from(last.saturating_sub(first)).unwrap_or(0);
    let fps = (track.samples.len() > 1 && span > 0)
        .then(|| (track.samples.len() - 1) as f64 * 1e6 / span as f64);
    track.duration_ticks = fps.map_or(0, |f| (track.samples.len() as f64 * 1e6 / f) as u64);
    track.fps = fps;
    Ok(track)
}

// TODO(proof #1217): every parameter-set span from Rattle lies inside `file` and converts
// directly into `Mp4ParameterSets` without panicking.
fn build_track(
    file: &[u8],
    info: &rv::VideoTrackInfo,
    raw_params: &[rv::ParamSpan],
    raw_samples: &[rv::VideoSample],
) -> Result<Mp4VideoTrack, Mp4Error> {
    let codec = match info.codec {
        rv::CODEC_H264 => MediaCodec::H264,
        rv::CODEC_HEVC => MediaCodec::Hevc,
        rv::CODEC_VP9 => MediaCodec::Vp9,
        _ => return Err(Mp4Error::UnsupportedCodec(info.fourcc)),
    };
    let mut params = Mp4ParameterSets {
        nal_length_size: info.nal_length_size,
        vps: Vec::new(),
        sps: Vec::new(),
        pps: Vec::new(),
    };
    for p in raw_params {
        let end = p.offset.saturating_add(p.len);
        let bytes = file
            .get(p.offset..end)
            .ok_or(Mp4Error::MalformedBox("parameter set out of bounds"))?
            .to_vec();
        match p.kind {
            rv::PARAM_VPS => params.vps.push(bytes),
            rv::PARAM_SPS => params.sps.push(bytes),
            rv::PARAM_PPS => params.pps.push(bytes),
            _ => {}
        }
    }
    let mut samples = Vec::with_capacity(raw_samples.len());
    for s in raw_samples {
        samples.push(Mp4Sample {
            offset: s.offset,
            size: s.size,
            dts_ticks: s.dts_ticks,
            pts_ticks: s.pts_ticks,
            duration_ticks: s.duration_ticks,
            is_keyframe: s.is_keyframe != 0,
        });
    }
    Ok(Mp4VideoTrack {
        codec,
        fourcc: info.fourcc,
        width: info.width,
        height: info.height,
        timescale: info.timescale,
        duration_ticks: info.duration_ticks,
        fps: None,
        params,
        samples,
        orientation: info.orientation,
    })
}

fn map_error(file: &[u8], info: &rv::VideoTrackInfo) -> Mp4Error {
    match info.err_code {
        rv::ERR_TRUNCATED_BOX => Mp4Error::TruncatedBox {
            kind: info.err_kind,
            offset: info.err_offset,
        },
        rv::ERR_INVALID_BOX_SIZE => Mp4Error::InvalidBoxSize {
            kind: info.err_kind,
            offset: info.err_offset,
            size: info.err_size,
        },
        rv::ERR_NO_VIDEO_TRACK => Mp4Error::NoVideoTrack,
        rv::ERR_UNSUPPORTED_CODEC => Mp4Error::UnsupportedCodec(info.err_kind),
        rv::ERR_UNSUPPORTED_FORMAT => {
            let end = info.err_span.offset.saturating_add(info.err_span.len);
            let raw = file.get(info.err_span.offset..end).unwrap_or(&[]);
            Mp4Error::UnsupportedFormat(String::from_utf8_lossy(raw).chars().take(40).collect())
        }
        rv::ERR_SAMPLE_OUT_OF_BOUNDS => Mp4Error::SampleOutOfBounds {
            index: info.err_index,
            offset: info.err_offset,
            size: info.err_size as usize,
        },
        rv::ERR_SAMPLE_LIMIT_EXCEEDED => Mp4Error::SampleLimitExceeded(info.err_index),
        rv::ERR_MP4_MISSING_MOOV => Mp4Error::MalformedBox("missing moov box"),
        rv::ERR_MP4_MISSING_HDLR => Mp4Error::MalformedBox("mdia missing hdlr box"),
        rv::ERR_MP4_HDLR_SHORT => Mp4Error::MalformedBox("hdlr box too short"),
        rv::ERR_MP4_MISSING_MDHD => Mp4Error::MalformedBox("mdia missing mdhd box"),
        rv::ERR_MP4_MISSING_MINF => Mp4Error::MalformedBox("mdia missing minf box"),
        rv::ERR_MP4_MISSING_STBL => Mp4Error::MalformedBox("minf missing stbl box"),
        rv::ERR_MP4_MISSING_STSD => Mp4Error::MalformedBox("stbl missing stsd box"),
        rv::ERR_MP4_MISSING_STSZ => Mp4Error::MalformedBox("stbl missing stsz box"),
        rv::ERR_MP4_SAMPLES_EXCEED_FILE => Mp4Error::MalformedBox("the samples add up to more than the file"),
        rv::ERR_MP4_TOO_MANY_PARAMS => Mp4Error::MalformedBox("too many bytes of parameter sets"),
        rv::ERR_MP4_MISSING_STTS => Mp4Error::MalformedBox("stbl missing stts box"),
        rv::ERR_MP4_MISSING_STCO => Mp4Error::MalformedBox("stbl missing stco/co64 box"),
        rv::ERR_MP4_MISSING_STSC => Mp4Error::MalformedBox("stbl missing stsc box"),
        rv::ERR_MP4_DTS_OVERFLOW => Mp4Error::MalformedBox("DTS overflows i64"),
        rv::ERR_MP4_MDHD_MISSING_VER => Mp4Error::MalformedBox("mdhd missing version"),
        rv::ERR_MP4_MDHD_V0_TRUNC => Mp4Error::MalformedBox("mdhd v0 truncated"),
        rv::ERR_MP4_MDHD_V1_TRUNC => Mp4Error::MalformedBox("mdhd v1 truncated"),
        rv::ERR_MP4_MDHD_BAD_VER => Mp4Error::MalformedBox("unsupported mdhd version"),
        rv::ERR_MP4_STSD_TRUNC => Mp4Error::MalformedBox("stsd truncated"),
        rv::ERR_MP4_STSD_ZERO => Mp4Error::MalformedBox("stsd has zero entries"),
        rv::ERR_MP4_STSD_NO_ENTRY => Mp4Error::MalformedBox("stsd missing entry box"),
        rv::ERR_MP4_VISUAL_ENTRY_TRUNC => Mp4Error::MalformedBox("video sample entry truncated"),
        rv::ERR_MP4_MISSING_AVCC => Mp4Error::MalformedBox("avc1/avc3 missing avcC box"),
        rv::ERR_MP4_MISSING_HVCC => Mp4Error::MalformedBox("hvc1/hev1 missing hvcC box"),
        rv::ERR_MP4_AVCC_SHORT => Mp4Error::MalformedBox("avcC header too short"),
        rv::ERR_MP4_AVCC_SPS_LEN => Mp4Error::MalformedBox("avcC truncated reading SPS len"),
        rv::ERR_MP4_AVCC_SPS_EXCEEDS => Mp4Error::MalformedBox("avcC SPS exceeds box"),
        rv::ERR_MP4_AVCC_MISSING_PPS => Mp4Error::MalformedBox("avcC missing PPS count"),
        rv::ERR_MP4_AVCC_PPS_LEN => Mp4Error::MalformedBox("avcC truncated reading PPS len"),
        rv::ERR_MP4_AVCC_PPS_EXCEEDS => Mp4Error::MalformedBox("avcC PPS exceeds box"),
        rv::ERR_MP4_HVCC_SHORT => Mp4Error::MalformedBox("hvcC header too short"),
        rv::ERR_MP4_HVCC_ARRAY_HDR => Mp4Error::MalformedBox("hvcC truncated array header"),
        rv::ERR_MP4_HVCC_ARRAY_CNT => Mp4Error::MalformedBox("hvcC truncated array NALU count"),
        rv::ERR_MP4_HVCC_NALU_LEN => Mp4Error::MalformedBox("hvcC truncated NALU len"),
        rv::ERR_MP4_HVCC_NALU_EXCEEDS => Mp4Error::MalformedBox("hvcC NALU exceeds box"),
        rv::ERR_MP4_STSZ_TRUNC => Mp4Error::MalformedBox("stsz truncated"),
        rv::ERR_MP4_STSZ_TABLE_TRUNC => Mp4Error::MalformedBox("stsz table truncated"),
        rv::ERR_MP4_STTS_TRUNC => Mp4Error::MalformedBox("stts truncated"),
        rv::ERR_MP4_STTS_OVERFLOW => Mp4Error::MalformedBox("stts overflow"),
        rv::ERR_MP4_STTS_TABLE_TRUNC => Mp4Error::MalformedBox("stts table truncated"),
        rv::ERR_MP4_STTS_FEWER => Mp4Error::MalformedBox("stts fewer entries than samples"),
        rv::ERR_MP4_CTTS_TRUNC => Mp4Error::MalformedBox("ctts truncated"),
        rv::ERR_MP4_CTTS_OVERFLOW => Mp4Error::MalformedBox("ctts overflow"),
        rv::ERR_MP4_CTTS_TABLE_TRUNC => Mp4Error::MalformedBox("ctts table truncated"),
        rv::ERR_MP4_STSS_TRUNC => Mp4Error::MalformedBox("stss truncated"),
        rv::ERR_MP4_STSS_TABLE_TRUNC => Mp4Error::MalformedBox("stss table truncated"),
        rv::ERR_MP4_STCO_TRUNC => Mp4Error::MalformedBox("stco truncated"),
        rv::ERR_MP4_STCO_TABLE_TRUNC => Mp4Error::MalformedBox("stco table truncated"),
        rv::ERR_MP4_CO64_TRUNC => Mp4Error::MalformedBox("co64 truncated"),
        rv::ERR_MP4_CO64_TABLE_TRUNC => Mp4Error::MalformedBox("co64 table truncated"),
        rv::ERR_MP4_STSC_TRUNC => Mp4Error::MalformedBox("stsc truncated"),
        rv::ERR_MP4_STSC_BAD_COUNT => Mp4Error::MalformedBox("invalid stsc entry count"),
        rv::ERR_MP4_STSC_TABLE_TRUNC => Mp4Error::MalformedBox("stsc table truncated"),
        rv::ERR_MP4_STSC_ZERO_CHUNK => Mp4Error::MalformedBox("stsc first_chunk must be >= 1"),
        rv::ERR_MP4_CHUNKS_SHORT => Mp4Error::MalformedBox("chunk table does not cover all samples"),
        rv::ERR_WEBM_NO_ID => Mp4Error::Webm("an element without an id"),
        rv::ERR_WEBM_NO_SIZE => Mp4Error::Webm("an element without a size"),
        rv::ERR_WEBM_UINT_WIDE => Mp4Error::Webm("a number of more than eight bytes"),
        rv::ERR_WEBM_ENCODED_TRACK => Mp4Error::Webm("the video track is compressed or encrypted once more"),
        rv::ERR_WEBM_BLOCK_NO_TRACK => Mp4Error::Webm("a block without a track"),
        rv::ERR_WEBM_BLOCK_CUT => Mp4Error::Webm("a block that is cut off"),
        rv::ERR_WEBM_LACING => Mp4Error::Webm("several frames in one block"),
        rv::ERR_WEBM_NO_HEADER => Mp4Error::Webm("no file header"),
        rv::ERR_WEBM_NO_SEGMENT => Mp4Error::Webm("no segment"),
        rv::ERR_WEBM_FRAMES_BEFORE_TRACKS => Mp4Error::Webm("frames before the list of tracks"),
        _ => Mp4Error::MalformedBox("unexpected video container parser error"),
    }
}
