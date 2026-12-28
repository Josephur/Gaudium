//! Reader of WebM / Matroska video files (RFC 8794, RFC 9559): the first video track with the place
//! and the time of each of its frames, as the MP4 reader gives them.

use super::mp4::{avc_parameters, hevc_parameters, Mp4Error, Mp4ParameterSets, Mp4Sample, Mp4VideoTrack, MAX_SAMPLE_COUNT};
use super::MediaCodec;

/// First bytes of every such file.
pub const SIGNATURE: [u8; 4] = gaudium_pictures::image::decode::video_file::EBML;

const EBML: u32 = 0x1a45_dfa3;
const SEGMENT: u32 = 0x1853_8067;
const INFO: u32 = 0x1549_a966;
const TICK_NS: u32 = 0x2a_d7b1;
const TRACKS: u32 = 0x1654_ae6b;
const TRACK_ENTRY: u32 = 0xae;
const TRACK_NUMBER: u32 = 0xd7;
const TRACK_TYPE: u32 = 0x83;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63a2;
const ENCODINGS: u32 = 0x6d80;
const VIDEO: u32 = 0xe0;
const WIDTH: u32 = 0xb0;
const HEIGHT: u32 = 0xba;
const CLUSTER: u32 = 0x1f43_b675;
const CLUSTER_TIME: u32 = 0xe7;
const SIMPLE_BLOCK: u32 = 0xa3;
const BLOCK_GROUP: u32 = 0xa0;
const BLOCK: u32 = 0xa1;
const REFERENCE: u32 = 0xfb;
/// Elements that stand beside a cluster, and so end one whose size is not given.
const BESIDE: [u32; 7] = [CLUSTER, INFO, TRACKS, 0x114d_9b74, 0x1c53_bb6b, 0x1941_a469, 0x1254_c367];

/// The most bytes of an element's id and size.
const MAX_HEAD: usize = 12;

type Res<T> = Result<T, Mp4Error>;

fn bad(what: &'static str) -> Mp4Error {
    Mp4Error::Webm(what)
}

/// A number of one to eight bytes whose first set bit tells its length; `None` for all ones, which
/// means that a size is not known.
fn number(b: &[u8]) -> Option<(Option<u64>, usize)> {
    let len = b.first()?.leading_zeros() as usize + 1;
    let v = b.get(..len).filter(|_| len <= 8)?.iter().fold(0u64, |n, &x| n << 8 | u64::from(x));
    let mask = (1u64 << (7 * len)) - 1;
    Some(((v & mask != mask).then_some(v & mask), len))
}

struct Element {
    id: u32,
    start: usize,
    end: usize,
    /// Whether the file gives its size.
    sized: bool,
    /// Whether it runs past the end of its parent.
    cut: bool,
}

/// The element at `at` of a parent that ends at `end`. One that runs past its parent is cut there.
fn element(file: &[u8], at: usize, end: usize) -> Res<Element> {
    let head = &file[at..end];
    let len = head.first().map_or(9, |b| b.leading_zeros() as usize + 1);
    let id = head.get(..len).filter(|_| len <= 4).ok_or(bad("an element without an id"))?;
    let id = id.iter().fold(0u32, |n, &x| n << 8 | u32::from(x));
    let (size, more) = number(&head[len..]).ok_or(bad("an element without a size"))?;
    let start = at + len + more;
    let stop = size.map_or(end, |s| usize::try_from(s).ok().and_then(|s| start.checked_add(s)).unwrap_or(usize::MAX));
    Ok(Element { id, start, end: stop.min(end), sized: size.is_some(), cut: stop > end })
}

/// The elements of `file[at..end]`, in order.
fn elements(file: &[u8], mut at: usize, end: usize) -> impl Iterator<Item = Res<Element>> + '_ {
    std::iter::from_fn(move || {
        if at >= end {
            return None;
        }
        let e = element(file, at, end);
        // (every element is at least two bytes long, so this ends)
        at = e.as_ref().map_or(end, |e| e.end);
        Some(e)
    })
}

fn uint(b: &[u8]) -> Res<u64> {
    (b.len() <= 8).then(|| b.iter().fold(0, |n, &x| n << 8 | u64::from(x))).ok_or(bad("a number of more than eight bytes"))
}

struct Track {
    number: u64,
    codec: MediaCodec,
    fourcc: [u8; 4],
    width: u32,
    height: u32,
    params: Mp4ParameterSets,
}

fn track(file: &[u8], entry: &Element) -> Res<Option<Track>> {
    let (mut number, mut kind, mut id, mut private, mut size) = (0, 0, &[][..], &[][..], (0, 0));
    let mut encoded = false;
    for e in elements(file, entry.start, entry.end) {
        let e = e?;
        let b = &file[e.start..e.end];
        match e.id {
            TRACK_NUMBER => number = uint(b)?,
            TRACK_TYPE => kind = uint(b)?,
            CODEC_ID => id = b,
            CODEC_PRIVATE => private = b,
            ENCODINGS => encoded = true,
            VIDEO => {
                for v in elements(file, e.start, e.end) {
                    let v = v?;
                    let n = || uint(&file[v.start..v.end]).map(|n| u32::try_from(n).unwrap_or(u32::MAX));
                    match v.id {
                        WIDTH => size.0 = n()?,
                        HEIGHT => size.1 = n()?,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if kind != 1 {
        return Ok(None);
    }
    if encoded {
        return Err(bad("the video track is compressed or encrypted once more"));
    }
    let id = String::from_utf8_lossy(id);
    let (codec, fourcc, params) = match id.trim_end_matches('\0') {
        "V_VP9" => (MediaCodec::Vp9, *b"vp09", Mp4ParameterSets::default()),
        "V_MPEG4/ISO/AVC" => (MediaCodec::H264, *b"avc1", avc_parameters(private)?),
        "V_MPEGH/ISO/HEVC" => (MediaCodec::Hevc, *b"hvc1", hevc_parameters(private)?),
        other => return Err(Mp4Error::UnsupportedFormat(other.chars().take(40).collect())),
    };
    Ok(Some(Track { number, codec, fourcc, width: size.0, height: size.1, params }))
}

/// Adds the frame of a block, when it is one of track `number`.
fn block(file: &[u8], at: (usize, usize), number_wanted: u64, cluster: i64, key: Option<bool>, to: &mut Vec<Mp4Sample>) -> Res<()> {
    let b = &file[at.0..at.1];
    let (track, n) = number(b).ok_or(bad("a block without a track"))?;
    if track != Some(number_wanted) {
        return Ok(());
    }
    let head = b.get(n..n + 3).ok_or(bad("a block that is cut off"))?;
    if head[2] & 0x06 != 0 {
        return Err(bad("several frames in one block"));
    }
    if to.len() == MAX_SAMPLE_COUNT {
        return Err(Mp4Error::SampleLimitExceeded(to.len() + 1));
    }
    let ticks = cluster.saturating_add(i64::from(i16::from_be_bytes([head[0], head[1]])));
    to.push(Mp4Sample {
        offset: at.0 + n + 3,
        size: b.len() - n - 3,
        dts_ticks: 0,
        pts_ticks: ticks,
        duration_ticks: 0,
        is_keyframe: key.unwrap_or(head[2] & 0x80 != 0),
    });
    Ok(())
}

/// Reads the first video track of a file. Times are in microseconds.
// TODO(rusty-bends-overhaul): the frames do not overlap and lie inside the file.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn demux(file: &[u8]) -> Res<Mp4VideoTrack> {
    #[cfg(feature = "rattle")]
    return super::container_rattle::demux_webm(file, || demux_in_rust(file));
    #[cfg(not(feature = "rattle"))]
    demux_in_rust(file)
}

pub(super) fn demux_in_rust(file: &[u8]) -> Res<Mp4VideoTrack> {
    let head = element(file, 0, file.len())?;
    if head.id != EBML || !head.sized {
        return Err(bad("no file header"));
    }
    let segment = element(file, head.end, file.len())?;
    if segment.id != SEGMENT {
        return Err(bad("no segment"));
    }
    let mut tick_ns = 1_000_000;
    let mut found: Option<Track> = None;
    let mut samples = Vec::new();
    // Clusters and their blocks are walked as one row of elements: a cluster may not say its size.
    let mut at = segment.start;
    let (mut cluster, mut time) = (None::<usize>, 0i64);
    while at < segment.end {
        if cluster.is_some_and(|end| at >= end) {
            cluster = None;
        }
        let end = cluster.unwrap_or(segment.end);
        let mut e = match element(file, at, end) {
            // A recording that was broken off plays up to its last whole frame.
            Err(_) if file.len() - at < MAX_HEAD && !samples.is_empty() => break,
            e => e?,
        };
        if BESIDE.contains(&e.id) {
            cluster = None;
            e = element(file, at, segment.end)?;
        }
        at = e.end;
        let b = &file[e.start..e.end];
        match e.id {
            INFO => {
                for i in elements(file, e.start, e.end) {
                    let i = i?;
                    if i.id == TICK_NS {
                        tick_ns = uint(&file[i.start..i.end])?.max(1);
                    }
                }
            }
            TRACKS => {
                let mut refused = None;
                for t in elements(file, e.start, e.end) {
                    let t = t?;
                    if t.id == TRACK_ENTRY && found.is_none() {
                        match track(file, &t) {
                            Ok(t) => found = t,
                            Err(e) => refused = refused.or(Some(e)),
                        }
                    }
                }
                if let (None, Some(e)) = (&found, refused) {
                    return Err(e);
                }
            }
            CLUSTER => {
                cluster = Some(if e.sized { e.end } else { segment.end });
                time = 0;
                at = e.start;
            }
            CLUSTER_TIME if cluster.is_some() => time = i64::try_from(uint(b)?).unwrap_or(i64::MAX),
            SIMPLE_BLOCK | BLOCK_GROUP if e.cut => {}
            SIMPLE_BLOCK | BLOCK_GROUP if cluster.is_some() => {
                let t = found.as_ref().ok_or(bad("frames before the list of tracks"))?;
                if e.id == SIMPLE_BLOCK {
                    block(file, (e.start, e.end), t.number, time, None, &mut samples)?;
                    continue;
                }
                let inner: Vec<Element> = elements(file, e.start, e.end).collect::<Res<_>>()?;
                let key = !inner.iter().any(|i| i.id == REFERENCE);
                for i in inner.iter().filter(|i| i.id == BLOCK) {
                    block(file, (i.start, i.end), t.number, time, Some(key), &mut samples)?;
                }
            }
            _ => {}
        }
    }
    let t = found.ok_or(Mp4Error::NoVideoTrack)?;
    samples.retain(|s| s.size > 0);
    let us = |ticks: i64| (i128::from(ticks) * i128::from(tick_ns) / 1000).clamp(0, i128::from(i64::MAX)) as i64;
    samples.iter_mut().for_each(|s| s.pts_ticks = us(s.pts_ticks));
    let (first, last) = samples.iter().fold((i64::MAX, 0), |(a, b), s| (a.min(s.pts_ticks), b.max(s.pts_ticks)));
    // The time of the last frame is not the end of the video, so the rate counts the steps between.
    let span = u64::try_from(last.saturating_sub(first)).unwrap_or(0);
    let fps = (samples.len() > 1 && span > 0).then(|| (samples.len() - 1) as f64 * 1e6 / span as f64);
    let duration_ticks = fps.map_or(0, |f| (samples.len() as f64 * 1e6 / f) as u64);
    Ok(Mp4VideoTrack {
        codec: t.codec,
        fourcc: t.fourcc,
        width: t.width,
        height: t.height,
        timescale: 1_000_000,
        duration_ticks,
        fps,
        params: t.params,
        samples,
        orientation: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id_bytes(id: u32) -> Vec<u8> {
        id.to_be_bytes().into_iter().skip_while(|&b| b == 0).collect()
    }

    fn el(id: u32, body: &[u8]) -> Vec<u8> {
        let mut v = id_bytes(id);
        v.extend((body.len() as u64 | 1 << 56).to_be_bytes());
        v.extend(body);
        v
    }

    /// The same without its size, as a live recording has it.
    fn open(id: u32, body: &[u8]) -> Vec<u8> {
        let mut v = id_bytes(id);
        v.push(0xff);
        v.extend(body);
        v
    }

    fn entry(kind: u8, codec: &str) -> Vec<u8> {
        let video = [el(WIDTH, &[1, 0x40]), el(HEIGHT, &[0xb4])].concat();
        el(TRACK_ENTRY, &[el(TRACK_NUMBER, &[kind]), el(TRACK_TYPE, &[kind]), el(CODEC_ID, codec.as_bytes()), el(VIDEO, &video)].concat())
    }

    fn simple(track: u8, time: i16, flags: u8, data: &[u8]) -> Vec<u8> {
        el(SIMPLE_BLOCK, &[&[0x80 | track], &time.to_be_bytes()[..], &[flags], data].concat())
    }

    fn file(segment: &[u8]) -> Vec<u8> {
        [el(EBML, &[]), open(SEGMENT, segment)].concat()
    }

    #[test]
    fn frames_get_their_place_and_time() {
        let tracks = el(TRACKS, &[entry(2, "A_OPUS"), entry(1, "V_VP9")].concat());
        let info = el(INFO, &el(TICK_NS, &1_000_000u32.to_be_bytes()));
        let group = el(BLOCK_GROUP, &[el(BLOCK, &[0x81, 0, 80, 0, 7, 7, 7]), el(REFERENCE, &[0xd8])].concat());
        let one = [el(CLUSTER_TIME, &[0]), simple(1, 0, 0x80, b"key"), simple(2, 3, 0x80, b"sound"), simple(1, 40, 0, b"next"), group].concat();
        let two = [el(CLUSTER_TIME, &[120]), simple(1, 0, 0, b"last")].concat();
        for f in [
            file(&[info.clone(), tracks.clone(), el(CLUSTER, &one), el(CLUSTER, &two)].concat()),
            file(&[info.clone(), tracks.clone(), open(CLUSTER, &one), open(CLUSTER, &two)].concat()),
        ] {
            let t = demux(&f).unwrap();
            assert_eq!((t.codec, t.width, t.height, t.fps), (MediaCodec::Vp9, 320, 180, Some(25.0)));
            let frames: Vec<&[u8]> = (0..t.samples.len()).map(|i| t.sample(i, &f).unwrap()).collect();
            assert_eq!(frames, [&b"key"[..], b"next", &[7, 7, 7], b"last"]);
            assert_eq!(t.samples.iter().map(|s| (s.pts_ticks, s.is_keyframe)).collect::<Vec<_>>(), [(0, true), (40_000, false), (80_000, false), (120_000, false)]);
        }
        // a recording that was broken off keeps its whole frames: cut in a head, and in a body
        let f = file(&[info, tracks, el(CLUSTER, &one)].concat());
        for lost in [30, 20] {
            assert_eq!(demux(&f[..f.len() - lost]).unwrap().samples.len(), 2, "{lost}");
        }
    }

    #[test]
    fn what_cannot_be_read_is_named() {
        let of = |tracks: &[u8]| demux(&file(&el(TRACKS, tracks))).unwrap_err().to_string();
        assert!(of(&entry(1, "V_AV1")).contains("the video is AV1"));
        assert!(of(&entry(1, "V_STRANGE")).contains("'V_STRANGE'"));
        assert!(of(&entry(2, "A_OPUS")).contains("no video track"));
        let laced = [el(TRACKS, &entry(1, "V_VP9")), el(CLUSTER, &simple(1, 0, 0x82, b"ab"))].concat();
        assert!(demux(&file(&laced)).unwrap_err().to_string().contains("several frames"));
        assert!(demux(&SIGNATURE).is_err());
    }

    #[test]
    fn damaged_files_end_in_an_error_or_in_frames_inside_the_file() {
        let good = file(&[el(TRACKS, &entry(1, "V_VP9")), open(CLUSTER, &[el(CLUSTER_TIME, &[0]), simple(1, 0, 0x80, b"key")].concat())].concat());
        for at in 0..good.len() {
            for v in [0, 1, 0x40, 0x80, 0xff] {
                let mut bad = good.clone();
                bad[at] = v;
                for f in [&bad[..], &bad[..at]] {
                    if let Ok(t) = demux(f) {
                        assert!((0..t.samples.len()).all(|i| t.sample(i, f).is_ok()));
                    }
                }
            }
        }
    }
}
