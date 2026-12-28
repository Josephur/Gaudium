//! The chunks of a PNG file and its IHDR.
use super::Span;

/// As `PngChunk` in `rt/src/media/png.rt`: the data of the chunk are `start..end` of the file.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub code: u8,
    pub kind: [u8; 4],
    pub crc: u32,
    pub start: usize,
    pub end: usize,
}

/// As `PngHead` there.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub code: u8,
    pub a: u8,
    pub depth: u8,
    pub colour: u8,
    pub interlaced: bool,
    pub sample_bits: u8,
    pub width: u32,
    pub height: u32,
    pub row: u64,
}

extern "C" {
    fn gr_png_chunk(b: *const u8, n: usize, pos: usize) -> Chunk;
    fn gr_png_ihdr(d: *const u8, n: usize) -> Head;
    fn gr_png_exif(b: *const u8, n: usize) -> Span;
}

/// The chunk at `pos`.
pub fn chunk(b: &[u8], pos: usize) -> Chunk {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_png_chunk(b.as_ptr(), b.len(), pos) }
}

/// What the data of an IHDR chunk say.
pub fn ihdr(d: &[u8]) -> Head {
    // SAFETY: as above.
    unsafe { gr_png_ihdr(d.as_ptr(), d.len()) }
}

/// Where the data of the `eXIf` chunk lie.
pub fn exif(b: &[u8]) -> Option<std::ops::Range<usize>> {
    // SAFETY: as above.
    unsafe { gr_png_exif(b.as_ptr(), b.len()) }.range()
}
