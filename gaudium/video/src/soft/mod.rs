//! Video decoding on the processor, for streams that no decoder core may get or where there is none.

mod arithmetic;
mod h264;
mod h264_cabac;
mod h264_cavlc;
mod h264_filter;
mod h264_intra;
mod h264_motion;
pub(crate) mod h264_reader;
mod h264_residual;
pub(crate) mod h264_vectors;
mod hevc;
mod hevc_cabac;
mod hevc_filter;
pub(crate) mod hevc_header;
mod hevc_intra;
mod hevc_motion;
mod hevc_residual;
mod hevc_vectors;
pub mod process;
mod sandbox;

use super::native::picture::Window;
use super::native::{Coded, Reorder};
use super::{Colour, MediaCodec};

/// A sample: `u8` for 8-bit pictures, `u16` for deeper ones.
pub trait Sample: Copy + Default + Send + Sync + 'static {
    fn get(self) -> i32;
    /// `v` is already inside the range of the bit depth.
    fn put(v: i32) -> Self;
}

impl Sample for u8 {
    #[inline(always)]
    fn get(self) -> i32 {
        i32::from(self)
    }
    #[inline(always)]
    fn put(v: i32) -> Self {
        v as u8
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn get(self) -> i32 {
        i32::from(self)
    }
    #[inline(always)]
    fn put(v: i32) -> Self {
        v as u16
    }
}

/// The visible part of a picture, in packed rows: luma, then Cb and Cr in turns. A side that is odd is
/// rounded up.
pub struct Shown {
    pub width: u32,
    pub height: u32,
    pub colour: Colour,
    /// One byte for each sample, or two in the full depth of a deeper picture.
    pub samples: Vec<u8>,
}

/// Cuts out what is visible of planes whose luma rows are `stride` long. `full`: with all bits of deep samples.
pub(crate) fn shown<S: Sample>(planes: &[Vec<S>; 3], stride: usize, win: Window, depth: [u32; 2], colour: Colour, full: bool) -> Shown {
    let (width, height) = (win.width.next_multiple_of(2), win.height.next_multiple_of(2));
    let [w, h, x, y] = [width, height, win.x, win.y].map(|v| v as usize);
    let full = full && depth != [8; 2];
    let mut samples = Vec::with_capacity(w * h * 3 / 2 * if full { 2 } else { 1 });
    let mut put = |v: i32, depth: u32| {
        if full {
            samples.extend((v as u16).to_le_bytes());
        } else {
            samples.push((v >> (depth - 8)) as u8);
        }
    };
    for row in planes[0].chunks_exact(stride).skip(y).take(h) {
        row[x..x + w].iter().for_each(|s| put(s.get(), depth[0]));
    }
    if planes[1].is_empty() {
        (0..w * h / 2).for_each(|_| put(1 << (depth[1] - 1), depth[1]));
    } else {
        let [b, r] = [1, 2].map(|i| planes[i].chunks_exact(stride / 2).skip(y / 2).take(h / 2));
        for (b, r) in b.zip(r) {
            for (b, r) in b[x / 2..][..w / 2].iter().zip(&r[x / 2..]) {
                put(b.get(), depth[1]);
                put(r.get(), depth[1]);
            }
        }
    }
    Shown { width, height, colour, samples }
}

enum Stream {
    H264(Box<h264::Stream>),
    Hevc(Box<hevc::Stream>),
}

/// Decodes the pictures of one stream, one access unit after the other.
pub struct Decoder {
    stream: Stream,
    out: Reorder<Shown>,
    most: (u32, u32),
    full: bool,
}

impl Decoder {
    /// Refuses pictures that are larger than `most`. `None` for a format that is not decoded here.
    pub fn new(codec: MediaCodec, most: (u32, u32)) -> Option<Self> {
        let stream = match codec {
            MediaCodec::H264 => Stream::H264(Box::new(h264::Stream::new())),
            MediaCodec::Hevc => Stream::Hevc(Box::new(hevc::Stream::new())),
            _ => return None,
        };
        Some(Self { stream, out: Reorder::new(), most, full: false })
    }

    /// Keeps all bits of the samples of deep pictures.
    pub fn full_depth(mut self) -> Self {
        self.full = true;
        self
    }

    fn decode(&mut self, packet: &[u8], wanted: bool) -> Result<Option<Coded<Shown>>, String> {
        match &mut self.stream {
            Stream::H264(s) => s.decode(packet, wanted, self.most, self.full),
            Stream::Hevc(s) => s.decode(packet, wanted, self.most, self.full),
        }
    }

    /// `wanted`: whether the caller will look at the picture.
    pub fn push(&mut self, packet: &[u8], wanted: bool) -> Result<(), String> {
        if let Some(c) = self.decode(packet, wanted)? {
            self.out.push(c);
        }
        Ok(())
    }

    /// Decodes the next access unit and gives its picture at once, in stream order, if it is wanted.
    pub fn picture(&mut self, packet: &[u8], wanted: bool) -> Result<Option<Shown>, String> {
        Ok(self.decode(packet, wanted)?.and_then(|c| c.frame))
    }

    /// The next picture in the order of showing.
    pub fn pull(&mut self) -> Option<Shown> {
        self.out.pull()
    }

    pub fn flush(&mut self) {
        self.out.release(0);
    }
}

/// One whole plane of a finished picture. `width` and `height` are the coded size (multiples of 16 for
/// luma, of 8 for chroma), at most 4096 for luma. `data.len() >= stride * height`.
pub struct Plane<'a, S> {
    pub data: &'a [S],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// A video of two key frames of 32x32, whose samples are stored as they are: all of one brightness each.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn small_video(light: [u8; 2], picture_parameters: &[u8]) -> (super::mp4::Mp4VideoTrack, Vec<u8>) {
    // The header of each slice up to the samples of its first macroblock.
    let units = [([0x88, 0x84, 0x86, 0x80], light[0]), ([0x88, 0x82, 0x21, 0xa0], light[1])].map(|(head, y)| {
        let mut unit = [&[0x65][..], &head].concat();
        for k in 0..4 {
            if k > 0 {
                unit.extend([0x0d, 0x00]);
            }
            unit.extend([[y; 256].as_slice(), &[128; 128]].concat());
        }
        unit.push(0x80);
        unit
    });
    let sps = vec![0x67, 66, 0, 10, 0xdc, 0x96, 0x40];
    small_track(MediaCodec::H264, units, [sps, [&[0x68], picture_parameters].concat()])
}
/// The same in HEVC.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn small_hevc(light: [u8; 2]) -> (super::mp4::Mp4VideoTrack, Vec<u8>) {
    let units = light.map(|y| {
        let mut unit = vec![0x26, 0x01, 0xaf];
        for head in [0x86, 0x8b, 0x91, 0x96] {
            unit.extend([[head, 0x80].as_slice(), &[y; 256], &[128; 128]].concat());
        }
        unit.extend([0xfe, 0x80]);
        unit
    });
    let sps = vec![0x42, 1, 1, 1, 0x60, 0, 0, 3, 0, 0x90, 0, 0, 3, 0, 0, 3, 0, 0x1e, 0xa0, 0x42, 0x08, 0x5f, 0xd6, 0xf1, 0x77, 0x5c, 0x10];
    small_track(MediaCodec::Hevc, units, [sps, vec![0x44, 0x01, 0xc0, 0x71, 0x80, 0xa4, 0x80]])
}
#[cfg(any(test, feature = "test-support"))]
fn small_track(codec: MediaCodec, units: [Vec<u8>; 2], [sps, pps]: [Vec<u8>; 2]) -> (super::mp4::Mp4VideoTrack, Vec<u8>) {
    use super::mp4::{Mp4ParameterSets, Mp4Sample, Mp4VideoTrack};
    let (mut file, mut samples) = (Vec::new(), Vec::new());
    for (i, unit) in units.into_iter().enumerate() {
        let (offset, size) = (file.len(), unit.len() + 4);
        file.extend((unit.len() as u32).to_be_bytes());
        file.extend(unit);
        samples.push(Mp4Sample { offset, size, dts_ticks: i as u64, pts_ticks: i as i64, duration_ticks: 1, is_keyframe: true });
    }
    let params = Mp4ParameterSets { nal_length_size: 4, vps: vec![], sps: vec![sps], pps: vec![pps] };
    let fourcc = if codec == MediaCodec::Hevc { *b"hvc1" } else { *b"avc1" };
    let track = Mp4VideoTrack { codec, fourcc, width: 32, height: 32, timescale: 25, duration_ticks: 2, fps: Some(25.0), params, samples, orientation: 1 };
    (track, file)
}
/// The same as an MP4 file, in H.264 or HEVC.
#[cfg(any(test, feature = "test-support"))]
pub fn small_file(light: [u8; 2], hevc: bool) -> Vec<u8> {
    let (t, file) = if hevc { small_hevc(light) } else { small_video(light, &CAVLC) };
    let units: Vec<&[u8]> = t.samples.iter().map(|s| &file[s.offset + 4..s.offset + s.size]).collect();
    super::mp4::tests::with_sets([&t.params.sps[0], &t.params.pps[0]], hevc, 32, 32, &units, None)
}
/// Picture parameters for CAVLC and for CABAC.
#[cfg(any(test, feature = "test-support"))]
pub(crate) const CAVLC: [u8; 3] = [0xce, 0x38, 0x80];
#[cfg(test)]
pub(crate) const CABAC: [u8; 3] = [0xee, 0x38, 0x80];
