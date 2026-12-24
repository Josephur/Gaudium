//! Memory for decoded pictures: the reference frames a core reads back, and the raster picture
//! its output unit writes. Used by every video codec.

use std::sync::Arc;

use super::mem::{DmaBuf, Memory, Span, ALIGN};
use super::regs::{base, Output, Regs, OUT_C_STRIDE, OUT_Y_STRIDE};
use super::vcmd::{PackedPlane, Packer};
use crate::media::{Colour, MediaDirection, MediaFrame, MediaSurface, PixelFormat};

/// The largest picture side that is accepted.
pub(super) const MAX_SIDE: u32 = 4096;

/// Coded size and sample depth of a stream's pictures, and the bytes of motion data of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::media) struct Shape {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub motion: usize,
}

impl Shape {
    /// `codec` needs more than `above` pixels on each side; the file allows `most`.
    // TODO(rusty-bends-overhaul): no picture is submitted with a side the core stalls on.
    pub fn check(&self, codec: &str, above: u32, most: Option<(u32, u32)>) -> Result<(), String> {
        let (w, h) = (self.width, self.height);
        if w.min(h) <= above {
            return Err(format!(
                "{codec} pictures of {w}x{h} pixels are too small for the decoder: each side must be larger than {above}"
            ));
        }
        match most {
            Some((a, b)) if w > a || h > b => Err(format!("the stream's pictures are {w}x{h} pixels, the file allows {a}x{b}")),
            _ => Ok(()),
        }
    }
}

/// Offsets of a reference frame's parts: 4x4 tiled luma and chroma, motion data, and the two
/// tables that say how the tiles are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    y_line: usize,
    c_line: usize,
    chroma: usize,
    motion: usize,
    y_table: usize,
    c_table: usize,
    len: usize,
}

impl Layout {
    // TODO(rusty-bends-overhaul): the parts do not overlap, and each is at least as large as what
    // the core writes for a picture of this shape.
    fn new(s: &Shape) -> Result<Self, String> {
        if s.width < 16 || s.height < 16 || s.width > MAX_SIDE || s.height > MAX_SIDE || !(8..=10).contains(&s.depth) {
            return Err(format!("no decoder memory layout for {}x{} at {} bits", s.width, s.height, s.depth));
        }
        let (w, h) = (s.width.next_multiple_of(16) as usize, s.height.next_multiple_of(16) as usize);
        let bytes = |samples: usize| (samples * s.depth as usize).div_ceil(8).next_multiple_of(32);
        let up = |n: usize| n.next_multiple_of(ALIGN);
        // A luma line holds four rows of samples, a chroma line two rows of pairs.
        let (y_line, c_line) = (bytes(s.width as usize * 4), bytes(s.width as usize * 2));
        let y = up(bytes(w * 4) * (h / 4));
        // One table byte per 8x8 block, rows of a multiple of 16 bytes. Chroma needs less.
        let table = up((w / 8).next_multiple_of(16) * (h / 8)) + 4096;
        let chroma = y;
        let motion = chroma + up(bytes(w * 2) * (h / 4)) + ALIGN;
        let y_table = motion + up(s.motion) + ALIGN;
        let c_table = y_table + table;
        Ok(Self { y_line, c_line, chroma, motion, y_table, c_table, len: c_table + table })
    }
}

/// One reference frame.
pub(super) struct Frame {
    buf: DmaBuf,
    at: Layout,
}

impl Frame {
    fn parts(&self) -> Result<[(usize, usize, Span); 5], String> {
        let a = &self.at;
        let s = |from: usize, to: usize| self.buf.span(from, to - from);
        Ok([
            (base::OUT_Y, base::REF_Y, s(0, a.chroma)?),
            (base::OUT_C, base::REF_C, s(a.chroma, a.motion)?),
            (base::OUT_MV, base::REF_MV, s(a.motion, a.y_table)?),
            (base::OUT_Y_TAB, base::REF_Y_TAB, s(a.y_table, a.c_table)?),
            (base::OUT_C_TAB, base::REF_C_TAB, s(a.c_table, a.len)?),
        ])
    }

    /// Makes this the frame that the core writes.
    pub fn as_output(&self, r: &mut Regs) -> Result<(), String> {
        for (out, _, s) in self.parts()? {
            r.addr(out, s);
        }
        let (y, c) = self.strides();
        r.set(OUT_Y_STRIDE, y);
        r.set(OUT_C_STRIDE, c);
        Ok(())
    }

    /// How the write packer joins this frame's writes.
    pub fn packer(&self, height: u32, grey: bool, wait: [u32; 2]) -> Result<Packer, String> {
        let [(.., y), (.., c), ..] = self.parts()?;
        let c_line = if grey { 0 } else { self.at.c_line };
        Ok(Packer {
            rows: height.div_ceil(8),
            lines: [
                PackedPlane { at: y, stride: self.at.y_line as u32, wait: wait[0] },
                PackedPlane { at: c, stride: c_line as u32, wait: wait[1] },
            ],
        })
    }

    /// Makes this reference frame number `slot`.
    pub fn as_reference(&self, r: &mut Regs, slot: usize) -> Result<(), String> {
        assert!(slot < 16);
        for (_, refs, s) in self.parts()? {
            r.addr(refs + 2 * slot, s);
        }
        Ok(())
    }
}

impl Frame {
    /// Gives the core this frame's motion data alone, as that of reference number `slot`.
    pub fn motion_as_reference(&self, r: &mut Regs, slot: usize) -> Result<(), String> {
        assert!(slot < 16);
        r.addr(base::REF_MV + 2 * slot, self.buf.span(self.at.motion, self.at.y_table - self.at.motion)?);
        Ok(())
    }

    /// Bytes of a row of luma and of chroma samples.
    pub fn strides(&self) -> (u32, u32) {
        (self.at.y_line as u32 / 4, self.at.c_line as u32 / 4)
    }
}

/// Reference frames of one shape. A frame is used again once nothing refers to it.
pub(super) struct Frames {
    shape: Shape,
    all: Vec<Arc<Frame>>,
}

impl Frames {
    pub fn new(shape: Shape) -> Self {
        Self { shape, all: Vec::new() }
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    // TODO(rusty-bends-overhaul): a frame that anything still refers to is never handed out.
    pub fn take(&mut self, m: &Arc<Memory>) -> Result<Arc<Frame>, String> {
        if let Some(f) = self.all.iter().find(|f| Arc::strong_count(f) == 1) {
            return Ok(Arc::clone(f));
        }
        let at = Layout::new(&self.shape)?;
        let f = Arc::new(Frame { buf: DmaBuf::new(m, at.len)?, at });
        self.all.push(Arc::clone(&f));
        Ok(f)
    }
}

/// The part of the coded picture that is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::media) struct Window {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// An NV12 picture in memory that the output unit fills. 10-bit samples come in the
/// low bits of 16-bit words.
pub(super) struct Raster {
    buf: DmaBuf,
    win: Window,
    deep: bool,
    stride: u32,
    chroma: usize,
}

impl Raster {
    pub fn new(m: &Arc<Memory>, win: Window, depth: u32) -> Result<Self, String> {
        let deep = depth > 8;
        let even = |n: u32| n.next_multiple_of(2);
        let stride = (even(win.width) << u32::from(deep)).next_multiple_of(ALIGN as u32);
        let chroma = stride as usize * even(win.height) as usize;
        let buf = DmaBuf::new(m, chroma + chroma / 2)?;
        Ok(Self { buf, win, deep, stride, chroma })
    }

    pub fn fits(&self, win: Window, depth: u32) -> bool {
        self.win == win && self.deep == (depth > 8)
    }

    pub fn output(&self, scaler: Span) -> Result<Output, String> {
        Ok(Output {
            luma: self.buf.span(0, self.chroma)?,
            chroma: self.buf.span(self.chroma, self.chroma / 2)?,
            scaler,
            stride: self.stride,
            deep: self.deep,
            crop_x: self.win.x,
            crop_y: self.win.y,
            width: self.win.width.next_multiple_of(2),
            height: self.win.height.next_multiple_of(2),
        })
    }

    /// Copies the picture out with packed rows, as 8-bit NV12.
    pub fn frame(&self, grey: bool, colour: Colour) -> Result<MediaFrame, String> {
        let (w, h) = (self.win.width.next_multiple_of(2) as usize, self.win.height.next_multiple_of(2) as usize);
        let mut v = Vec::with_capacity(w * h * 3 / 2);
        let rows = if grey { h } else { h * 3 / 2 };
        for row in self.buf.bytes().chunks_exact(self.stride as usize).take(rows) {
            if self.deep {
                v.extend(row[..2 * w].chunks_exact(2).map(|s| (u16::from_le_bytes([s[0], s[1]]) >> 2) as u8));
            } else {
                v.extend_from_slice(&row[..w]);
            }
        }
        v.resize(w * h * 3 / 2, 128);
        let s = MediaSurface::from_host_ram(w as u32, h as u32, PixelFormat::Nv12, MediaDirection::Decode, v)?;
        Ok(MediaFrame { surface: s, pts_ns: 0, colour })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes the card was seen to use for these shapes.
    #[test]
    fn too_small_and_too_large_pictures_are_refused() {
        let ask = |width, height, above, most| Shape { width, height, depth: 8, motion: 0 }.check("VP9", above, most);
        assert!(ask(72, 72, 64, None).is_ok() && ask(16, 16, 0, None).is_ok());
        for (w, h) in [(64, 640), (640, 64), (8, 8)] {
            assert!(ask(w, h, 64, None).unwrap_err().contains("each side must be larger than 64"));
        }
        assert!(ask(128, 128, 64, Some((128, 128))).is_ok());
        assert!(ask(136, 128, 64, Some((128, 128))).unwrap_err().contains("the file allows 128x128"));
    }

    #[test]
    fn layouts_hold_what_the_core_writes() {
        for (width, height, depth, motion, y, c, table, lines) in [
            (1920, 1088, 8, 8160 * 80, 2_088_960, 1_044_480, 32_640, (7680, 3840)),
            (1368, 768, 8, 22 * 12 * 256, 1_056_768, 528_384, 16_896, (5472, 2752)),
            (856, 480, 8, 14 * 8 * 256, 414_720, 207_360, 6_720, (3424, 1728)),
            (640, 360, 10, 10 * 6 * 256, 288_000, 144_000, 3_648, (3200, 1600)),
        ] {
            let a = Layout::new(&Shape { width, height, depth, motion }).unwrap();
            assert_eq!((a.y_line, a.c_line), lines);
            assert!(a.chroma >= y && a.motion - a.chroma >= c && a.y_table - a.motion >= motion);
            assert!(a.c_table - a.y_table >= table && a.len - a.c_table >= table);
        }
        for (width, height, depth) in [(8, 64, 8), (64, 8192, 8), (64, 64, 12)] {
            assert!(Layout::new(&Shape { width, height, depth, motion: 0 }).is_err());
        }
    }
}
