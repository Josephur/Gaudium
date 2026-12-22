//! Page images: the image XObjects a page without a text layer draws (a scanned page), as image
//! files the vision path reads (`crate::vision::decode`).
//!
//! - A DCT stream is a JPEG file: it is handed on as it is.
//! - Samples (unfiltered, or through the stream filters the text reader decodes: Flate, LZW,
//!   RunLength, ASCII hex and 85, with PNG predictors) become a binary PPM. DeviceGray,
//!   DeviceRGB, DeviceCMYK, CalGray, CalRGB, ICCBased (by its component count) and Indexed over
//!   those are converted to RGB, at 1, 2, 4, 8 or 16 bits per component, with a `/Decode`
//!   array; an image mask is black on white. A bitmap with more pixels than the request's media
//!   may hold is reduced by a whole factor (a box average) until it fits.
//! - JPX, CCITT fax and JBIG2 images, and images in the Lab, Separation and DeviceN colour
//!   spaces, are not decoded: the page's note names what stopped them.
//!
//! The page is not rendered: only the images it draws are taken, each as it is stored (an image
//! drawn turned or cropped is handed on unturned and whole), and nothing drawn over them.
//!
//! Every size taken from the file is checked before it is used; the samples read were charged
//! to the document's decode budget when they were decoded, the bitmap made from them is charged
//! to it too, and each row is a step of the work budget.

use super::doc::Doc;
use super::lex::{Obj, Stream};
use super::Fail;

/// What the page images of one request may be: the limits of the media path that reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLimits {
    /// Largest image file the media path takes.
    pub max_bytes: u64,
    /// Largest canvas (width x height) the media path decodes.
    pub max_pixels: u64,
    /// Most images and videos of one request.
    pub max_items: u64,
}

/// One image of a page, as an image file.
#[derive(Debug, Clone, PartialEq)]
pub struct PageImage {
    /// The page that draws it, from 1.
    pub page: usize,
    /// `image/jpeg` or `image/x-portable-pixmap`.
    pub media: &'static str,
    pub bytes: Vec<u8>,
}

/// An image XObject read: an image file, or why it was not taken.
pub(crate) enum Read {
    File(&'static str, Vec<u8>),
    Skip(String),
}

/// The colour spaces converted to RGB.
#[derive(Debug, Clone, PartialEq)]
enum Cs {
    Gray,
    Rgb,
    Cmyk,
    /// `hival + 1` entries of the base space's components, one byte each.
    Indexed { base: Box<Cs>, hival: usize, lut: Vec<u8> },
}

impl Cs {
    fn components(&self) -> usize {
        match self {
            Cs::Gray | Cs::Indexed { .. } => 1,
            Cs::Rgb => 3,
            Cs::Cmyk => 4,
        }
    }
}

/// Keeps a broken limit as the error and turns another failure into a reason to skip.
fn soft<T>(r: Result<T, Fail>, why: &str) -> Result<Result<T, String>, Fail> {
    match r {
        Ok(x) => Ok(Ok(x)),
        Err(e @ Fail::TooLarge(_)) => Err(e),
        Err(e) => Ok(Err(format!("{why} ({e})"))),
    }
}

/// Reads one image XObject as an image file.
pub(crate) fn read(doc: &mut Doc, s: &Stream, lim: &ImageLimits) -> Result<Read, Fail> {
    let d = &s.dict;
    let int = |doc: &mut Doc, key: &[u8]| -> Result<Option<i64>, Fail> {
        Ok(doc.entry(d, key)?.as_int())
    };
    let (Some(w), Some(h)) = (int(doc, b"Width")?, int(doc, b"Height")?) else {
        return Ok(Read::Skip("an image without its size".into()));
    };
    // TODO(rusty-bends-overhaul): a page image's width and height are within 1..=2^24 before
    // any size is computed from them.
    const MAX_SIDE: i64 = 1 << 24;
    if !(1..=MAX_SIDE).contains(&w) || !(1..=MAX_SIDE).contains(&h) {
        return Ok(Read::Skip(format!("an image of {w}x{h} pixels")));
    }
    let (w, h) = (w as usize, h as usize);
    let mask = matches!(doc.entry(d, b"ImageMask")?, Obj::Bool(true));
    let (data, filter) = match soft(doc.decode_image(s, 0), "an image whose data are damaged")? {
        Ok(x) => x,
        Err(why) => return Ok(Read::Skip(why)),
    };
    match filter {
        Some("DCTDecode") if !mask => {
            if !data.starts_with(&[0xFF, 0xD8]) {
                return Ok(Read::Skip("a JPEG image whose data are damaged".into()));
            }
            return Ok(Read::File("image/jpeg", data));
        }
        Some(f) => {
            return Ok(Read::Skip(format!(
                "an image in {f}, which this server does not decode"
            )))
        }
        None => {}
    }
    let bpc = if mask {
        1
    } else {
        int(doc, b"BitsPerComponent")?.unwrap_or(8)
    };
    if ![1, 2, 4, 8, 16].contains(&bpc) {
        return Ok(Read::Skip(format!("an image of {bpc} bits per component")));
    }
    let cs = if mask {
        Cs::Gray
    } else {
        let o = doc.entry(d, b"ColorSpace")?;
        match colour_space(doc, &o, 0)? {
            Ok(cs) => cs,
            Err(why) => return Ok(Read::Skip(why)),
        }
    };
    let decode: Vec<f64> = match doc.entry_direct(d, b"Decode", 1)? {
        Obj::Array(a) => a.iter().filter_map(Obj::as_f64).collect(),
        _ => Vec::new(),
    };
    let bitmap = Bitmap {
        w,
        h,
        n: cs.components(),
        bpc: bpc as u32,
        cs,
        mask,
        decode,
    };
    bitmap.ppm(doc, &data, lim)
}

/// The colour space of an image, or why it is not converted. `depth`: 1 inside an Indexed
/// space (whose base is not Indexed again).
fn colour_space(doc: &mut Doc, o: &Obj, depth: u32) -> Result<Result<Cs, String>, Fail> {
    let o = doc.get(o)?;
    let not = |name: &[u8]| {
        Ok(Err(format!(
            "an image in the {} colour space, which this server does not convert",
            String::from_utf8_lossy(name)
        )))
    };
    let device = |name: &[u8]| match name {
        b"DeviceGray" | b"G" | b"CalGray" => Some(Cs::Gray),
        b"DeviceRGB" | b"RGB" | b"CalRGB" => Some(Cs::Rgb),
        b"DeviceCMYK" | b"CMYK" => Some(Cs::Cmyk),
        _ => None,
    };
    let a = match &o {
        Obj::Null => return Ok(Err("an image without a colour space".into())),
        Obj::Name(n) => return device(n).map_or_else(|| not(n), |cs| Ok(Ok(cs))),
        Obj::Array(a) if !a.is_empty() => a.clone(),
        _ => return Ok(Err("an image whose colour space is damaged".into())),
    };
    let Some(family) = doc.get(&a[0])?.as_name().map(<[u8]>::to_vec) else {
        return Ok(Err("an image whose colour space is damaged".into()));
    };
    match &family[..] {
        b"CalGray" => Ok(Ok(Cs::Gray)),
        b"CalRGB" => Ok(Ok(Cs::Rgb)),
        b"ICCBased" => {
            let profile = match a.get(1) {
                Some(p) => doc.get(p)?,
                None => Obj::Null,
            };
            let n = match profile.as_dict() {
                Some(pd) => doc.entry(pd, b"N")?.as_int(),
                None => None,
            };
            match n {
                Some(1) => Ok(Ok(Cs::Gray)),
                Some(3) => Ok(Ok(Cs::Rgb)),
                Some(4) => Ok(Ok(Cs::Cmyk)),
                _ => Ok(Err("an image with an ICC profile of an unknown component count".into())),
            }
        }
        b"Indexed" | b"I" if depth == 0 => {
            let base = match a.get(1) {
                Some(b) => match colour_space(doc, b, 1)? {
                    Ok(cs) => cs,
                    Err(why) => return Ok(Err(why)),
                },
                None => return Ok(Err("an indexed image without a base colour space".into())),
            };
            let hival = match a.get(2) {
                Some(x) => doc.get(x)?.as_int(),
                None => None,
            };
            let Some(hival) = hival.filter(|v| (0..=255).contains(v)) else {
                return Ok(Err("an indexed image whose palette size is damaged".into()));
            };
            let hival = hival as usize;
            let table = match a.get(3) {
                Some(t) => doc.get(t)?,
                None => Obj::Null,
            };
            let mut lut = match table {
                Obj::Str(b) => b.to_vec(),
                Obj::Stream(st) => match soft(doc.decode(&st, 0), "an image whose palette is damaged")? {
                    Ok(b) => b,
                    Err(why) => return Ok(Err(why)),
                },
                _ => return Ok(Err("an indexed image without its palette".into())),
            };
            // a palette shorter than its size reads black past its end
            lut.resize((hival + 1) * base.components(), 0);
            Ok(Ok(Cs::Indexed {
                base: Box::new(base),
                hival,
                lut,
            }))
        }
        other => not(other),
    }
}

/// An image's samples and how to read them.
struct Bitmap {
    w: usize,
    h: usize,
    /// Components per pixel.
    n: usize,
    bpc: u32,
    cs: Cs,
    mask: bool,
    decode: Vec<f64>,
}

/// The whole factor a `w` x `h` bitmap is reduced by so that it holds at most `cap` pixels.
pub(crate) fn reduction(w: usize, h: usize, cap: u64) -> usize {
    let cap = cap.max(1);
    // no factor below the square root of the ratio fits: start just under it
    let mut f = ((w as f64 * h as f64 / cap as f64).sqrt() as usize)
        .saturating_sub(1)
        .max(1);
    // TODO(rusty-bends-overhaul): the reduced canvas, ceil(w/f) x ceil(h/f), holds at most
    // `cap` pixels, and f is the smallest whole factor that gives it.
    while (w.div_ceil(f) as u64) * (h.div_ceil(f) as u64) > cap {
        f += 1;
    }
    f
}

impl Bitmap {
    /// For each component, each sample value mapped through `/Decode`: a level in 0..=255, or
    /// for an Indexed image the palette entry.
    fn tables(&self) -> Vec<Vec<u16>> {
        let maxv = ((1u32 << self.bpc) - 1) as f64;
        (0..self.n)
            .map(|c| {
                let (lo, hi) = match (self.decode.get(2 * c), self.decode.get(2 * c + 1)) {
                    (Some(&lo), Some(&hi)) => (lo, hi),
                    _ => match &self.cs {
                        Cs::Indexed { .. } => (0.0, maxv),
                        _ => (0.0, 1.0),
                    },
                };
                (0..=maxv as u32)
                    .map(|s| {
                        let v = lo + s as f64 * (hi - lo) / maxv;
                        match &self.cs {
                            Cs::Indexed { hival, .. } => v.round().clamp(0.0, *hival as f64) as u16,
                            _ => (v.clamp(0.0, 1.0) * 255.0).round() as u16,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// The image as a binary PPM, reduced to fit the media limits.
    fn ppm(&self, doc: &mut Doc, data: &[u8], lim: &ImageLimits) -> Result<Read, Fail> {
        let (w, h, n) = (self.w, self.h, self.n);
        let row_bits = (w as u128) * (n as u128) * (self.bpc as u128);
        let row_bytes = row_bits.div_ceil(8);
        // TODO(rusty-bends-overhaul): a page image's rows are read only from its decoded data;
        // rows past its end are white, and only when the data hold at least half of them.
        let rows_in = if row_bytes == 0 {
            0
        } else {
            (data.len() as u128 / row_bytes).min(h as u128) as usize
        };
        if rows_in * 2 < h {
            return Ok(Read::Skip(format!(
                "an image whose data hold {rows_in} of its {h} rows"
            )));
        }
        let row_bytes = row_bytes as usize;
        // the canvas handed on: within the media path's canvas and file limits
        const HEADER: u64 = 32;
        let cap = lim
            .max_pixels
            .min(lim.max_bytes.saturating_sub(HEADER) / 3);
        if cap == 0 {
            return Ok(Read::Skip("an image, which the media limits leave no room for".into()));
        }
        let f = reduction(w, h, cap);
        let (ow, oh) = (w.div_ceil(f), h.div_ceil(f));
        let header = format!("P6\n{ow} {oh}\n255\n");
        let out_len = header.len() + ow * oh * 3;
        doc.budget.take(out_len as u64)?;
        let tables = self.tables();
        let mut out = Vec::with_capacity(out_len);
        out.extend_from_slice(header.as_bytes());
        let mut sums = vec![0u32; ow * 3];
        let mut counts = vec![0u32; ow];
        let mut rgb_row = vec![0u8; w * 3];
        let mut comp = [0u16; 4];
        for y in 0..h {
            doc.work.take(1)?;
            if y < rows_in {
                let row = &data[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..w {
                    for (c, slot) in comp.iter_mut().enumerate().take(n) {
                        let s = sample(row, x * n + c, self.bpc);
                        *slot = tables[c][s as usize];
                    }
                    let px = self.rgb(&comp);
                    rgb_row[x * 3..x * 3 + 3].copy_from_slice(&px);
                }
            } else {
                rgb_row.fill(255);
            }
            for x in 0..w {
                let o = x / f;
                for c in 0..3 {
                    sums[o * 3 + c] += u32::from(rgb_row[x * 3 + c]);
                }
                counts[o] += 1;
            }
            if (y + 1) % f == 0 || y + 1 == h {
                for o in 0..ow {
                    let k = counts[o].max(1);
                    for c in 0..3 {
                        out.push(((sums[o * 3 + c] + k / 2) / k) as u8);
                    }
                }
                sums.fill(0);
                counts.fill(0);
            }
        }
        Ok(Read::File("image/x-portable-pixmap", out))
    }

    /// One pixel's RGB from its mapped components.
    fn rgb(&self, comp: &[u16; 4]) -> [u8; 3] {
        let level = |v: u16| v.min(255) as u8;
        if self.mask {
            // a mask paints (black) where its sample maps to 0
            return if comp[0] == 0 { [0; 3] } else { [255; 3] };
        }
        match &self.cs {
            Cs::Gray => [level(comp[0]); 3],
            Cs::Rgb => [level(comp[0]), level(comp[1]), level(comp[2])],
            Cs::Cmyk => cmyk(level(comp[0]), level(comp[1]), level(comp[2]), level(comp[3])),
            Cs::Indexed { base, lut, .. } => {
                let m = base.components();
                let e = &lut[comp[0] as usize * m..comp[0] as usize * m + m];
                match **base {
                    Cs::Gray => [e[0]; 3],
                    Cs::Rgb => [e[0], e[1], e[2]],
                    Cs::Cmyk => cmyk(e[0], e[1], e[2], e[3]),
                    Cs::Indexed { .. } => [0; 3],
                }
            }
        }
    }
}

/// Sample `i` of a row of `bpc`-bit samples (big-endian, packed from the high bit).
fn sample(row: &[u8], i: usize, bpc: u32) -> u32 {
    match bpc {
        8 => u32::from(row[i]),
        16 => u32::from(row[2 * i]) << 8 | u32::from(row[2 * i + 1]),
        _ => {
            let bit = i * bpc as usize;
            let byte = row[bit / 8];
            let shift = 8 - bpc as usize - bit % 8;
            (u32::from(byte) >> shift) & ((1 << bpc) - 1)
        }
    }
}

/// CMYK ink levels to RGB (no profile: the plain complement).
fn cmyk(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    let ch = |v: u8| ((255 - u32::from(v)) * (255 - u32::from(k)) / 255) as u8;
    [ch(c), ch(m), ch(y)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduction_is_the_smallest_whole_factor_that_fits() {
        assert_eq!(reduction(100, 100, 10_000), 1);
        assert_eq!(reduction(100, 100, 9_999), 2);
        assert_eq!(reduction(2550, 3300, 1_000_000), 3);
        for (w, h, cap) in [(1, 1, 1), (7, 3, 4), (5000, 7000, 2_000_000), (1 << 24, 1, 1000)] {
            let f = reduction(w, h, cap);
            assert!((w.div_ceil(f) * h.div_ceil(f)) as u64 <= cap);
            if f > 1 {
                assert!((w.div_ceil(f - 1) * h.div_ceil(f - 1)) as u64 > cap);
            }
        }
    }

    #[test]
    fn samples_unpack_from_the_high_bit() {
        assert_eq!(sample(&[0b1010_0000], 0, 1), 1);
        assert_eq!(sample(&[0b1010_0000], 1, 1), 0);
        assert_eq!(sample(&[0b1010_0000], 2, 1), 1);
        assert_eq!(sample(&[0b1101_0010], 1, 2), 0b01);
        assert_eq!(sample(&[0xAB], 1, 4), 0xB);
        assert_eq!(sample(&[1, 2], 0, 16), 0x0102);
    }

    #[test]
    fn cmyk_is_the_complement_under_black() {
        assert_eq!(cmyk(0, 0, 0, 0), [255, 255, 255]);
        assert_eq!(cmyk(255, 0, 0, 0), [0, 255, 255]);
        assert_eq!(cmyk(0, 0, 0, 255), [0, 0, 0]);
    }
}
