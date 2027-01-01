//! Host decoders for the image files a request carries: JPEG, PNG, GIF, WebP, BMP and binary
//! PPM, each written for this crate (no dependencies) and bit-exact with the decoder of the
//! checkpoint's reference image processor, so the patch rows the tower gets are the rows the
//! reference pipeline computes from the same file.
//!
//! This module picks the decoder from the file's first bytes (never from a declared media
//! type), applies the EXIF orientation the way the reference loader does, and gives animations
//! (GIF, WebP) as frames with their display times. Size limits are checked from the header,
//! before a decoder allocates pixel buffers (`DecodeLimits::check_canvas`).

pub mod types;

mod bmp;
mod gif;
pub mod inflate;
mod jpeg;
mod png;
pub mod video_file;
pub use png::png_of;
mod vp8;
mod vp8l;
mod webp;

pub use types::{DecodeLimits, Scan, Still};

use gaudium_base::core::vision::mirror;
use crate::image::RgbImage;

/// An image file format this crate decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg,
    Png,
    Gif,
    Webp,
    Bmp,
    Ppm,
}

impl ImageFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Jpeg => "JPEG",
            Self::Png => "PNG",
            Self::Gif => "GIF",
            Self::Webp => "WebP",
            Self::Bmp => "BMP",
            Self::Ppm => "PPM",
        }
    }
}

#[cfg(feature = "rattle")]
gaudium_both::same_bits_by_eq!(ImageFormat);

/// What one language reads of the head of a file of each format, for the comparison and the race of the two in
/// `crate::media_both`.
#[cfg(feature = "rattle")]
pub(crate) mod heads {
    pub(crate) use super::gif::heads as gif;
    pub(crate) use super::jpeg::heads as jpeg;
    pub(crate) use super::png::heads as png;
    pub(crate) use super::webp::heads as webp;

    pub(crate) fn bmp(bytes: &[u8], rattle: bool) -> impl PartialEq + std::fmt::Debug {
        super::bmp::Header::heads(bytes, rattle)
    }

    /// The format by the signature, and where the EXIF block of a JPEG and of a PNG file lies.
    pub(crate) fn signature(bytes: &[u8], rattle: bool) -> impl PartialEq + std::fmt::Debug {
        use gaudium_rattle::media;
        if rattle {
            (super::signature_in_rattle(bytes), media::jpeg::exif(bytes), media::png::exif(bytes))
        } else {
            (super::signature_in_rust(bytes), super::jpeg_exif_in_rust(bytes), super::png_exif_in_rust(bytes))
        }
    }

    /// The orientation that an EXIF block says.
    pub(crate) fn orientation(tiff: &[u8], rattle: bool) -> u8 {
        if rattle {
            gaudium_rattle::media::exif_orientation(tiff)
        } else {
            super::exif_orientation_in_rust(tiff)
        }
    }
}

/// The format that the first bytes of a file are the signature of.
#[doc(hidden)]
pub fn signature_in_rust(bytes: &[u8]) -> Option<ImageFormat> {
    let at = |off: usize, sig: &[u8]| bytes.get(off..off + sig.len()) == Some(sig);
    if at(0, &[0xFF, 0xD8, 0xFF]) {
        return Some(ImageFormat::Jpeg);
    }
    if at(0, &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some(ImageFormat::Png);
    }
    if at(0, b"GIF87a") || at(0, b"GIF89a") {
        return Some(ImageFormat::Gif);
    }
    if at(0, b"RIFF") && at(8, b"WEBP") {
        return Some(ImageFormat::Webp);
    }
    if at(0, b"BM") {
        return Some(ImageFormat::Bmp);
    }
    if at(0, b"P6") {
        return Some(ImageFormat::Ppm);
    }
    None
}

#[cfg(feature = "rattle")]
#[doc(hidden)]
pub fn signature_in_rattle(bytes: &[u8]) -> Option<ImageFormat> {
    Some(match gaudium_rattle::media::image_sniff(bytes) {
        1 => ImageFormat::Jpeg,
        2 => ImageFormat::Png,
        3 => ImageFormat::Gif,
        4 => ImageFormat::Webp,
        5 => ImageFormat::Bmp,
        6 => ImageFormat::Ppm,
        _ => return None,
    })
}

/// The format of a file by its signature, or why it cannot be decoded.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn sniff(bytes: &[u8]) -> Result<ImageFormat, String> {
    #[cfg(feature = "rattle")]
    let format = gaudium_both::both::run(gaudium_both::both::Part::Media, bytes.len(), || signature_in_rust(bytes), || signature_in_rattle(bytes));
    #[cfg(not(feature = "rattle"))]
    let format = signature_in_rust(bytes);
    if let Some(format) = format {
        return Ok(format);
    }
    let at = |off: usize, sig: &[u8]| bytes.get(off..off + sig.len()) == Some(sig);
    const TAKES: &str = "JPEG, PNG, GIF, WebP and BMP are decoded";
    // containers a client may send by mistake: name them, so the error says what to do
    let video = video_file::is_video_file(bytes) || at(0, b"RIFF") && at(8, b"AVI ") || at(0, b"OggS");
    if video {
        return Err(
            "this is a video file, not an image: send it as a video part, as its frames or as an animated GIF / WebP".into(),
        );
    }
    if at(4, b"ftyp") {
        return Err(format!("AVIF / HEIC images are not decoded ({TAKES})"));
    }
    if at(0, b"II*\0") || at(0, b"MM\0*") {
        return Err(format!("TIFF images are not decoded ({TAKES})"));
    }
    if bytes.is_empty() {
        return Err("the image is empty".into());
    }
    Err(format!("not an image this server decodes ({TAKES})"))
}

/// Orientation (1..=8) stored in an EXIF block (a TIFF structure); 1 when there is none or the
/// block cannot be read.
// TODO(proof #1217): the orientation is 1 to 8 for every block, and no entry is read outside it
// (`gr_exif_orientation` in gaudium/rattle/rt/src/media.rt proves it of the Rattle text).
#[cfg_attr(feature = "rattle", track_caller)]
pub fn exif_orientation(tiff: &[u8]) -> u8 {
    #[cfg(feature = "rattle")]
    return gaudium_both::both::run(gaudium_both::both::Part::Media, tiff.len(), || exif_orientation_in_rust(tiff), || gaudium_rattle::media::exif_orientation(tiff));
    #[cfg(not(feature = "rattle"))]
    exif_orientation_in_rust(tiff)
}

#[doc(hidden)]
pub fn exif_orientation_in_rust(tiff: &[u8]) -> u8 {
    let le = match tiff.get(..4) {
        Some([b'I', b'I', 42, 0]) => true,
        Some([b'M', b'M', 0, 42]) => false,
        _ => return 1,
    };
    let u16_at = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off.checked_add(2)?)?;
        Some(u32::from(if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }))
    };
    let u32_at = |off: usize| -> Option<u32> {
        let b = tiff.get(off..off.checked_add(4)?)?;
        Some(if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let read = || -> Option<u8> {
        let ifd = u32_at(4)? as usize;
        let n = u16_at(ifd)? as usize;
        for k in 0..n {
            let e = ifd.checked_add(2)?.checked_add(k.checked_mul(12)?)?;
            if u16_at(e)? != 0x0112 {
                continue;
            }
            // SHORT or LONG, one value, stored in the entry itself
            let v = match (u16_at(e + 2)?, u32_at(e + 4)?) {
                (3, 1) => u16_at(e + 8)?,
                (4, 1) => u32_at(e + 8)?,
                _ => return None,
            };
            return (1..=8).contains(&v).then_some(v as u8);
        }
        None
    };
    read().unwrap_or(1)
}

/// The image turned as its EXIF orientation asks (orientations 5..=8 swap the sides).
pub fn apply_orientation(img: RgbImage, orientation: u8) -> RgbImage {
    if !(2..=8).contains(&orientation) {
        return img;
    }
    let (data, width, height) = turned::<3>(&img.data, img.width, img.height, orientation);
    RgbImage {
        width,
        height,
        data,
    }
}

/// `data` (`w` x `h` pixels of `N` bytes) turned as EXIF `orientation` (2..=8) asks, with its
/// new width and height.
fn turned<const N: usize>(
    data: &[u8],
    w: usize,
    h: usize,
    orientation: u8,
) -> (Vec<u8>, usize, usize) {
    let swap = orientation >= 5;
    let (ow, oh) = if swap { (h, w) } else { (w, h) };
    let mut out = vec![0u8; ow * oh * N];
    for y in 0..oh {
        for x in 0..ow {
            // the source pixel shown at (x, y)
            let (sx, sy) = match orientation {
                2 => (mirror(x, w), y),
                3 => (mirror(x, w), mirror(y, h)),
                4 => (x, mirror(y, h)),
                5 => (y, x),
                6 => (y, mirror(x, h)),
                7 => (mirror(y, w), mirror(x, h)),
                _ => (mirror(y, w), x),
            };
            let (s, d) = ((sy * w + sx) * N, (y * ow + x) * N);
            out[d..d + N].copy_from_slice(&data[s..s + N]);
        }
    }
    (out, ow, oh)
}

/// What becomes of an image's transparency (`Still::alpha`) on its way to the processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaRule {
    /// Dropped: the stored colour samples (the reference library's `convert("RGB")`).
    Drop,
    /// Composited onto a grey checkerboard after the EXIF turn (`checkerboard`).
    Checkerboard,
    /// Composited onto solid white `(255, 255, 255)` after the EXIF turn (`composite_white`),
    /// matching the Pixtral / Mistral v15 image processor.
    White,
}

/// Lays `img` with per-pixel `alpha` onto solid white `(255, 255, 255)`: each channel becomes
/// `(c * a + 255 * (255 - a) + 127) / 255`.
// TODO(proof #1217): alpha holds one byte per pixel of img, and every output channel
// lies between the stored channel and 255 (inclusive).
pub fn composite_white(img: &mut RgbImage, alpha: &[u8]) -> Result<(), String> {
    if alpha.len() != img.width * img.height {
        return Err("the alpha plane does not have the image's size".into());
    }
    let (px, _) = img.data.as_chunks_mut::<3>();
    for (p, &a) in px.iter_mut().zip(alpha) {
        if a == 255 {
            continue;
        }
        let a = u32::from(a);
        let bg = 255u32 * (255 - a) + 127;
        for c in p.iter_mut() {
            *c = ((u32::from(*c) * a + bg) / 255) as u8;
        }
    }
    Ok(())
}

/// Square side and the two grey levels of the checkerboard a transparent image is laid on.
const CHECKER: (usize, u8, u8) = (8, 204, 153);

/// Lays `img` with per-pixel `alpha` onto a grey checkerboard of 8-pixel squares (204 where
/// the square's row plus column is even, 153 elsewhere): each channel becomes
/// `(c * a + bg * (255 - a) + 127) / 255`, as the reference image processor of the Inkling 2
/// family composites an image that has transparency data.
// TODO(proof #1217): alpha holds one byte per pixel of img, and every output channel
// lies between the stored channel and the square's grey (inclusive).
pub fn checkerboard(img: &mut RgbImage, alpha: &[u8]) -> Result<(), String> {
    if alpha.len() != img.width * img.height {
        return Err("the alpha plane does not have the image's size".into());
    }
    let (side, even, odd) = CHECKER;
    let (px, _) = img.data.as_chunks_mut::<3>();
    for (i, (p, &a)) in px.iter_mut().zip(alpha).enumerate() {
        if a == 255 {
            continue;
        }
        let (y, x) = (i / img.width, i % img.width);
        let bg = u32::from(if (y / side + x / side) % 2 == 0 { even } else { odd });
        let a = u32::from(a);
        for c in p.iter_mut() {
            *c = ((u32::from(*c) * a + bg * (255 - a) + 127) / 255) as u8;
        }
    }
    Ok(())
}

/// The EXIF block of a JPEG file: the payload of its first APP1 `Exif` segment before the
/// first scan.
// TODO(proof #1217): the EXIF block of a JPEG or a PNG file lies inside the file (`gr_jpeg_exif` and
// `gr_png_exif` in gaudium/rattle/rt/src/media prove it of the Rattle text).
#[cfg_attr(feature = "rattle", track_caller)]
fn jpeg_exif(bytes: &[u8]) -> Option<&[u8]> {
    #[cfg(feature = "rattle")]
    let at = gaudium_both::both::run(gaudium_both::both::Part::Media, bytes.len(), || jpeg_exif_in_rust(bytes), || gaudium_rattle::media::jpeg::exif(bytes));
    #[cfg(not(feature = "rattle"))]
    let at = jpeg_exif_in_rust(bytes);
    bytes.get(at?)
}

/// Where that block lies.
#[doc(hidden)]
pub fn jpeg_exif_in_rust(bytes: &[u8]) -> Option<std::ops::Range<usize>> {
    let mut pos = 2usize;
    loop {
        // a marker: 0xFF (fill bytes repeat it), then the code
        if *bytes.get(pos)? != 0xFF {
            return None;
        }
        while *bytes.get(pos + 1)? == 0xFF {
            pos += 1;
        }
        let code = bytes[pos + 1];
        pos += 2;
        match code {
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 | 0xDA => return None,
            _ => {}
        }
        let len = usize::from(u16::from_be_bytes([*bytes.get(pos)?, *bytes.get(pos + 1)?]));
        let seg = bytes.get(pos + 2..pos.checked_add(len.max(2))?)?;
        if code == 0xE1 && seg.starts_with(b"Exif\0\0") {
            return Some(pos + 8..pos + len);
        }
        pos += len.max(2);
    }
}

/// The payload of a PNG file's `eXIf` chunk.
#[cfg_attr(feature = "rattle", track_caller)]
fn png_exif(bytes: &[u8]) -> Option<&[u8]> {
    #[cfg(feature = "rattle")]
    let at = gaudium_both::both::run(gaudium_both::both::Part::Media, bytes.len(), || png_exif_in_rust(bytes), || gaudium_rattle::media::png::exif(bytes));
    #[cfg(not(feature = "rattle"))]
    let at = png_exif_in_rust(bytes);
    bytes.get(at?)
}

/// Where that payload lies.
#[doc(hidden)]
pub fn png_exif_in_rust(bytes: &[u8]) -> Option<std::ops::Range<usize>> {
    let mut pos = 8usize;
    loop {
        let head = bytes.get(pos..pos.checked_add(8)?)?;
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let body = pos + 8;
        match &head[4..8] {
            b"eXIf" => {
                let end = body.checked_add(len)?;
                return (end <= bytes.len()).then_some(body..end);
            }
            b"IEND" => return None,
            _ => pos = body.checked_add(len)?.checked_add(4)?,
        }
    }
}

/// What a file's header tells: its format, its size as shown (EXIF orientation applied) and
/// its frame count (1 for a still image).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    pub format: ImageFormat,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
}

/// Reads a file's header without decoding pixels.
pub fn probe(bytes: &[u8]) -> Result<Probe, String> {
    let format = sniff(bytes)?;
    let named = |e: String| format!("{}: {e}", format.name());
    let (width, height, frames, orientation) = match format {
        ImageFormat::Jpeg => {
            let (w, h) = jpeg::probe(bytes).map_err(named)?;
            (w, h, 1, jpeg_exif(bytes).map_or(1, exif_orientation))
        }
        ImageFormat::Png => {
            let (w, h) = png::probe(bytes).map_err(named)?;
            (w, h, 1, png_exif(bytes).map_or(1, exif_orientation))
        }
        ImageFormat::Bmp => {
            let (w, h) = bmp::probe(bytes).map_err(named)?;
            (w, h, 1, 1)
        }
        ImageFormat::Gif => {
            let s = gif::scan(bytes).map_err(named)?;
            (s.width, s.height, s.delays_ms.len().max(1), 1)
        }
        ImageFormat::Webp => {
            let s = webp::scan(bytes).map_err(named)?;
            let n = s.delays_ms.len().max(1);
            // an animation is shown as stored; a still image is turned
            let o = if n > 1 {
                1
            } else {
                s.exif.as_deref().map_or(1, exif_orientation)
            };
            (s.width, s.height, n, o)
        }
        ImageFormat::Ppm => {
            let img = RgbImage::parse_ppm(bytes)?;
            (img.width, img.height, 1, 1)
        }
    };
    let (width, height) = if orientation >= 5 {
        (height, width)
    } else {
        (width, height)
    };
    Ok(Probe {
        format,
        width,
        height,
        frames,
    })
}

fn oriented(s: Still) -> Result<(RgbImage, Option<Vec<u8>>), String> {
    let orientation = s.exif.as_deref().map_or(1, exif_orientation);
    let (w, h) = (s.width, s.height);
    let img = apply_orientation(RgbImage::from_raw(w, h, s.rgb)?, orientation);
    let alpha = s.alpha.map(|alpha| {
        if (2..=8).contains(&orientation) {
            turned::<1>(&alpha, w, h, orientation).0
        } else {
            alpha
        }
    });
    Ok((img, alpha))
}

/// Preserve unassociated alpha for the edit encoder.
pub fn edit_image(bytes: &[u8], limits: &DecodeLimits) -> Result<(RgbImage, Option<Vec<u8>>), String> {
    match sniff(bytes)? {
        ImageFormat::Png => oriented(png::decode(bytes, limits)?),
        ImageFormat::Jpeg => oriented(jpeg::decode(bytes, limits)?),
        ImageFormat::Webp => oriented(webp::decode(bytes, limits)?),
        _ => Err("use PNG, JPEG or WebP for image edits".into()),
    }
}

fn still_to_image(mut s: Still, rule: AlphaRule) -> Result<RgbImage, String> {
    if let AlphaRule::Drop = rule {
        s.alpha = None;
    }
    let (mut img, alpha) = oriented(s)?;
    match (rule, alpha) {
        (AlphaRule::Checkerboard, Some(alpha)) => checkerboard(&mut img, &alpha)?,
        (AlphaRule::White, Some(alpha)) => composite_white(&mut img, &alpha)?,
        _ => {}
    }
    Ok(img)
}

/// Decodes an image file (frame 0 of an animation) to RGB8, turned as its EXIF orientation
/// asks: what the reference loader hands to the image processor. Transparency is dropped.
pub fn decode_image(bytes: &[u8], limits: &DecodeLimits) -> Result<RgbImage, String> {
    decode_image_with(bytes, limits, AlphaRule::Drop)
}

/// `decode_image` with the processor's rule for transparency.
pub fn decode_image_with(
    bytes: &[u8],
    limits: &DecodeLimits,
    rule: AlphaRule,
) -> Result<RgbImage, String> {
    let format = sniff(bytes)?;
    let named = |e: String| format!("{}: {e}", format.name());
    let image = |s: Still| still_to_image(s, rule);
    match format {
        ImageFormat::Jpeg => jpeg::decode(bytes, limits).and_then(image),
        ImageFormat::Png => png::decode(bytes, limits).and_then(image),
        ImageFormat::Bmp => bmp::decode(bytes, limits).and_then(image),
        ImageFormat::Gif => gif::decode(bytes, limits).and_then(image),
        ImageFormat::Webp => webp::decode(bytes, limits).and_then(image),
        ImageFormat::Ppm => RgbImage::parse_ppm(bytes).and_then(|img| {
            limits.check_canvas(img.width, img.height)?;
            Ok(img)
        }),
    }
    .map_err(named)
}

/// Canvas size and the display time of every frame of an animation file (GIF, WebP), without
/// decoding pixels. A still image of those formats is one frame.
pub fn scan_frames(bytes: &[u8]) -> Result<Scan, String> {
    let format = sniff(bytes)?;
    match format {
        ImageFormat::Gif => gif::scan(bytes),
        ImageFormat::Webp => webp::scan(bytes),
        other => Err(format!(
            "a {} file holds no animation (animated GIF and WebP are taken)",
            other.name()
        )),
    }
    .map_err(|e| format!("{}: {e}", format.name()))
}

/// Takes one decoded frame: `(width, height, rgb)`.
pub type FrameSink<'a> = dyn FnMut(usize, usize, &[u8]) -> Result<(), String> + 'a;

/// Decodes the frames `wanted` (ascending frame indices; an index may repeat) of an animation
/// file, each composited as it is shown, and hands them to `sink(width, height, rgb)` in the
/// order of `wanted`. Frames after the last wanted one are not decoded. The canvas stays inside
/// the decoder: a caller that keeps a smaller copy of each frame never holds them all at full
/// size.
pub fn decode_frames(
    bytes: &[u8],
    limits: &DecodeLimits,
    wanted: &[usize],
    sink: &mut FrameSink<'_>,
) -> Result<(), String> {
    let format = sniff(bytes)?;
    let named = |e: String| format!("{}: {e}", format.name());
    if wanted.windows(2).any(|w| w[0] > w[1]) {
        return Err("frame indices must ascend".into());
    }
    let Some(&last) = wanted.last() else {
        return Ok(());
    };
    // the size is needed inside the callback, before the decoder returns it
    let scan = scan_frames(bytes)?;
    let (width, height) = (scan.width, scan.height);
    let mut next = 0usize;
    let mut failed: Option<String> = None;
    let mut keep = |index: usize, _delay: u32, rgb: &[u8]| -> bool {
        while next < wanted.len() && wanted[next] == index {
            if rgb.len() != width * height * 3 {
                failed = Some("a frame does not have the canvas size".into());
                return false;
            }
            if let Err(e) = sink(width, height, rgb) {
                failed = Some(e);
                return false;
            }
            next += 1;
        }
        index < last
    };
    match format {
        ImageFormat::Gif => gif::decode_frames(bytes, limits, &mut keep),
        ImageFormat::Webp => webp::decode_frames(bytes, limits, &mut keep),
        other => Err(format!(
            "a {} file holds no animation (animated GIF and WebP are taken)",
            other.name()
        )),
    }
    .map_err(named)?;
    if let Some(e) = failed {
        return Err(e);
    }
    if next != wanted.len() {
        return Err(named(format!(
            "the file holds fewer frames than asked for (frame {} is missing)",
            wanted[next]
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn vision_fixture(dir: &str, name: &str) -> Vec<u8> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/vision/");
    let path = format!("{root}{dir}/{name}");
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read fixture {path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ppm(w: usize, h: usize, data: &[u8]) -> Vec<u8> {
        let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
        f.extend_from_slice(data);
        f
    }

    #[test]
    fn sniff_goes_by_signature_and_names_what_it_refuses() {
        assert_eq!(sniff(&[0xFF, 0xD8, 0xFF, 0xE0]).unwrap(), ImageFormat::Jpeg);
        assert_eq!(sniff(b"\x89PNG\r\n\x1a\n....").unwrap(), ImageFormat::Png);
        assert_eq!(sniff(b"GIF89a....").unwrap(), ImageFormat::Gif);
        assert_eq!(sniff(b"RIFF\x10\0\0\0WEBPVP8 ").unwrap(), ImageFormat::Webp);
        assert_eq!(sniff(b"BM......").unwrap(), ImageFormat::Bmp);
        assert_eq!(sniff(b"P6\n1 1\n255\n\0\0\0").unwrap(), ImageFormat::Ppm);
        assert!(sniff(b"\0\0\0\x20ftypisom....")
            .unwrap_err()
            .contains("video file"));
        assert!(sniff(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0])
            .unwrap_err()
            .contains("video file"));
        assert!(sniff(b"RIFF\x10\0\0\0AVI LIST")
            .unwrap_err()
            .contains("video file"));
        assert!(sniff(b"\0\0\0\x20ftypavif....")
            .unwrap_err()
            .contains("AVIF"));
        assert!(sniff(b"II*\0\x08\0\0\0").unwrap_err().contains("TIFF"));
        assert!(sniff(b"").unwrap_err().contains("empty"));
        assert!(sniff(b"<svg xmlns=").unwrap_err().contains("JPEG, PNG"));
    }

    /// A minimal EXIF block with one IFD entry: the orientation.
    fn exif(le: bool, value: u16) -> Vec<u8> {
        let mut t = Vec::new();
        let p16 =
            |t: &mut Vec<u8>, v: u16| t.extend(if le { v.to_le_bytes() } else { v.to_be_bytes() });
        let p32 =
            |t: &mut Vec<u8>, v: u32| t.extend(if le { v.to_le_bytes() } else { v.to_be_bytes() });
        t.extend(if le { *b"II" } else { *b"MM" });
        p16(&mut t, 42);
        p32(&mut t, 8);
        p16(&mut t, 1);
        p16(&mut t, 0x0112);
        p16(&mut t, 3);
        p32(&mut t, 1);
        p16(&mut t, value);
        p16(&mut t, 0);
        p32(&mut t, 0);
        t
    }

    #[test]
    fn exif_orientation_reads_both_byte_orders_and_survives_garbage() {
        for o in 1..=8u16 {
            assert_eq!(exif_orientation(&exif(true, o)), o as u8);
            assert_eq!(exif_orientation(&exif(false, o)), o as u8);
        }
        assert_eq!(exif_orientation(&exif(true, 0)), 1);
        assert_eq!(exif_orientation(&exif(true, 9)), 1);
        assert_eq!(exif_orientation(b""), 1);
        assert_eq!(exif_orientation(b"II*\0\xff\xff\xff\xff"), 1);
        let whole = exif(false, 6);
        for cut in 0..whole.len() {
            let _ = exif_orientation(&whole[..cut]);
        }
    }

    /// Reference results for a 3x2 image with pixel values 1..=6 (red channel): what the
    /// reference image library's EXIF transpose gives for each orientation, row-major.
    #[test]
    fn orientations_match_the_reference_transpose() {
        let img = || RgbImage {
            width: 3,
            height: 2,
            data: (1..=6u8).flat_map(|v| [v, 0, 0]).collect(),
        };
        let red = |i: RgbImage| -> (usize, usize, Vec<u8>) {
            (i.width, i.height, i.data.chunks(3).map(|p| p[0]).collect())
        };
        let want: [(usize, usize, [u8; 6]); 8] = [
            (3, 2, [1, 2, 3, 4, 5, 6]),
            (3, 2, [3, 2, 1, 6, 5, 4]),
            (3, 2, [6, 5, 4, 3, 2, 1]),
            (3, 2, [4, 5, 6, 1, 2, 3]),
            (2, 3, [1, 4, 2, 5, 3, 6]),
            (2, 3, [4, 1, 5, 2, 6, 3]),
            (2, 3, [6, 3, 5, 2, 4, 1]),
            (2, 3, [3, 6, 2, 5, 1, 4]),
        ];
        for (k, (w, h, px)) in want.iter().enumerate() {
            let (gw, gh, got) = red(apply_orientation(img(), k as u8 + 1));
            assert_eq!(
                (gw, gh, got.as_slice()),
                (*w, *h, px.as_slice()),
                "orientation {}",
                k + 1
            );
        }
        // values outside 1..=8 leave the image alone
        assert_eq!(apply_orientation(img(), 0), img());
        assert_eq!(apply_orientation(img(), 9), img());
    }

    fn fnv1a64(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// The image fixtures of the decoders (frame 0 of an animation) the reference image
    /// library reports transparency data for, through the Inkling 2 rule, against the RGB the
    /// reference image processor feeds its tower (`tests/data/vision/inkling2/
    /// make_alpha_refs.py`): the file, its size and the FNV-1a hash of the RGB. Every other
    /// fixture has no alpha, so the rule leaves it as the plain decode (whose pixels each
    /// decoder's own tests check).
    #[test]
    fn transparent_stills_match_the_reference_composite() {
        const REFS: &[(&str, usize, usize, u64)] = &[
            ("png/apng_first_frame.png", 17, 13, 0x94f5f8e17e1b377d),
            ("png/grey8_trns.png", 17, 13, 0xd185b0edaf35c9cf),
            ("png/greya16.png", 17, 13, 0x19973ec5a51886bb),
            ("png/greya8.png", 17, 13, 0x3edea833fd73c38f),
            ("png/greya8_adam7.png", 17, 13, 0x0e3c5c315be142d6),
            ("png/pal8_trns.png", 17, 13, 0xfd21abdd1871ac1a),
            ("png/rgb16_trns.png", 17, 13, 0x40f144bb72ee38b2),
            ("png/rgba16.png", 17, 13, 0x41e67a0e9c3ba59b),
            ("png/rgba16_adam7.png", 17, 13, 0xe7ec9724dde26c97),
            ("png/rgba8.png", 17, 13, 0xba7f85e5ae987a85),
            ("png/rgba8_stored.png", 17, 13, 0x72ad03f950307c8f),
            ("gif/anim_first_previous.gif", 14, 10, 0xdb3749e0c2b829c3),
            ("gif/anim_first_small.gif", 20, 16, 0x857e38de242a4ddf),
            ("gif/anim_table_after_none.gif", 6, 4, 0x44c1af41e0c2a2c4),
            ("gif/still_offset_transparent.gif", 24, 16, 0xd0ce96f88522a23c),
            ("webp/anim_alpha_ll_f0.webp", 12, 9, 0x1c73c25766d79d49),
            ("webp/anim_alpha_ll_f1.webp", 12, 9, 0x4acbd547314a2431),
            ("webp/anim_alpha_ll_f2.webp", 12, 9, 0x306f9cc8fb4b8a4b),
            ("webp/anim_alpha_ll_f3.webp", 12, 9, 0xf7aa6bed47a062af),
            ("webp/anim_alpha_raw_f0.webp", 12, 9, 0x1c73c25766d79d49),
            ("webp/anim_alpha_raw_f1.webp", 12, 9, 0x4acbd547314a2431),
            ("webp/anim_alpha_raw_f2.webp", 12, 9, 0x306f9cc8fb4b8a4b),
            ("webp/anim_alpha_raw_f3.webp", 12, 9, 0xf7aa6bed47a062af),
            ("webp/anim_first_small.webp", 20, 14, 0xb903bb051fa5d0ae),
            ("webp/anim_ll_20x15.webp", 20, 15, 0xc515903fd27241f7),
            ("webp/anim_lossy_20x15.webp", 20, 15, 0xc7dfa5ef725fceb5),
            ("webp/anim_mux_ll.webp", 24, 18, 0x579776b586463924),
            ("webp/anim_mux_mixed.webp", 24, 18, 0x909875ce27550ba5),
            ("webp/la_24x18.webp", 24, 18, 0xa8081b54f8297b5d),
            ("webp/ll_photo_alpha_31x16.webp", 31, 16, 0xf72d6a8a47814e8a),
            ("webp/ll_synth_a.webp", 2, 23, 0x7f0230e6c6ca6cfd),
            ("webp/ll_synth_b.webp", 8, 3, 0x48d523cdb4a79c94),
            ("webp/ll_synth_c.webp", 9, 2, 0xf228ba4fbae7e270),
            ("webp/still_unannounced_24x18.webp", 24, 18, 0x38555a708e43fd41),
            ("bmp/rgb32_abgr_v4.bmp", 13, 7, 0x7b0e6958b447d745),
            ("bmp/rgb32_bgar_v5.bmp", 13, 7, 0x049acf882714ddfc),
            ("bmp/rgb32_bgra_v5.bmp", 13, 7, 0x70c49f23be282967),
            ("bmp/rgb32_rgba_v5.bmp", 13, 7, 0xde91b59edc3a9ee7),
            ("bmp/rgb32_zero_masks_v5.bmp", 13, 7, 0x70c49f23be282967),
        ];
        let limits = DecodeLimits { max_pixels: 1 << 24 };
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/vision/");
        let mut bad = Vec::new();
        for &(name, w, h, hash) in REFS {
            let bytes = std::fs::read(format!("{root}{name}")).unwrap();
            let got = decode_image_with(&bytes, &limits, AlphaRule::Checkerboard)
                .map(|img| (img.width, img.height, fnv1a64(&img.data)));
            if got != Ok((w, h, hash)) {
                bad.push(format!("{name}: got {got:?}, reference {w}x{h} {hash:#x}"));
            }
        }
        let mut plain = 0;
        for dir in ["png", "gif", "webp", "bmp"] {
            for entry in std::fs::read_dir(format!("{root}{dir}")).unwrap() {
                let file = entry.unwrap().file_name().into_string().unwrap();
                let name = format!("{dir}/{file}");
                if file.ends_with(".py") || REFS.iter().any(|r| r.0 == name) {
                    continue;
                }
                let bytes = std::fs::read(format!("{root}{name}")).unwrap();
                let Ok(img) = decode_image(&bytes, &limits) else {
                    continue;
                };
                plain += 1;
                let laid = decode_image_with(&bytes, &limits, AlphaRule::Checkerboard);
                if laid.as_ref() != Ok(&img) {
                    bad.push(format!("{name}: has no transparency, yet the rule changes it"));
                }
            }
        }
        assert!(plain > 50, "only {plain} plain fixtures found");
        assert!(bad.is_empty(), "{} differ:\n{}", bad.len(), bad.join("\n"));
    }

    #[test]
    fn the_checkerboard_lies_under_the_alpha_and_turns_with_the_image() {
        // 17 x 2 pixels, every channel 0: alpha 0 shows the square's grey, 255 the pixel,
        // 128 the rounded mix
        let mut img = RgbImage {
            width: 17,
            height: 2,
            data: vec![0; 17 * 2 * 3],
        };
        let mut alpha = vec![0u8; 34];
        alpha[1] = 255;
        alpha[9] = 128;
        checkerboard(&mut img, &alpha).unwrap();
        let red: Vec<u8> = img.data.chunks(3).map(|p| p[0]).collect();
        assert_eq!(&red[..3], &[204, 0, 204]);
        assert_eq!(red[8], 153);
        assert_eq!(red[9], ((153 * 127 + 127) / 255) as u8);
        assert_eq!(red[16], 204);
        assert!(checkerboard(&mut img, &alpha[1..]).is_err());

        // the alpha plane turns with the pixels: orientation 6 puts the left column on top
        let (plane, w, h) = turned::<1>(&[1, 2, 3, 4, 5, 6], 3, 2, 6);
        assert_eq!((w, h, plane), (2, 3, vec![4, 1, 5, 2, 6, 3]));
    }

    #[test]
    fn composite_white_blends_alpha_onto_white() {
        let mut img = RgbImage {
            width: 3,
            height: 1,
            data: vec![10, 20, 30, 40, 50, 60, 100, 0, 200],
        };
        composite_white(&mut img, &[0, 255, 128]).unwrap();
        assert_eq!(&img.data[0..3], &[255, 255, 255]);
        assert_eq!(&img.data[3..6], &[40, 50, 60]);
        assert_eq!(
            &img.data[6..9],
            &[
                ((100 * 128 + 255 * 127 + 127) / 255) as u8,
                ((255 * 127 + 127) / 255) as u8,
                ((200 * 128 + 255 * 127 + 127) / 255) as u8,
            ]
        );
        assert!(composite_white(&mut img, &[0, 0]).is_err());
    }

    #[test]
    fn ppm_goes_through_probe_and_decode_under_the_canvas_limit() {
        let f = ppm(2, 1, &[1, 2, 3, 4, 5, 6]);
        let p = probe(&f).unwrap();
        assert_eq!(
            (p.format, p.width, p.height, p.frames),
            (ImageFormat::Ppm, 2, 1, 1)
        );
        let lim = DecodeLimits { max_pixels: 2 };
        assert_eq!(decode_image(&f, &lim).unwrap().data, vec![1, 2, 3, 4, 5, 6]);
        let small = DecodeLimits { max_pixels: 1 };
        assert!(decode_image(&f, &small)
            .unwrap_err()
            .contains("larger than the limit"));
        assert!(scan_frames(&f).unwrap_err().contains("no animation"));
    }
}
