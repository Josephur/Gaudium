//! The markers of a JPEG file and its frame header.
use super::Span;

/// As `JpegMarker` in `rt/src/media/jpeg.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Marker {
    pub found: u8,
    pub code: u8,
    pub after: usize,
}

/// As `JpegSegment` there: the body of the segment is `start..end` of the file.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub code: u8,
    pub start: usize,
    pub end: usize,
}

/// As `JpegComponent` there.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Component {
    pub id: u8,
    pub h: u8,
    pub v: u8,
    pub tq: u8,
    pub h_expand: usize,
    pub v_expand: usize,
    pub data_w: usize,
    pub data_h: usize,
    pub blocks_w: usize,
    pub blocks_h: usize,
    pub mcu_blocks_w: usize,
    pub mcu_blocks_h: usize,
}

/// As `JpegFrame` there. `count` of the components are set.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub code: u8,
    pub a: u8,
    pub count: u8,
    pub width: usize,
    pub height: usize,
    pub mcus_x: usize,
    pub mcus_y: usize,
    pub components: [Component; 4],
}

extern "C" {
    fn gr_jpeg_open(b: *const u8, n: usize) -> u8;
    fn gr_jpeg_marker(b: *const u8, n: usize, from: usize) -> Marker;
    fn gr_jpeg_segment(b: *const u8, n: usize, pos: usize, loose: bool) -> Segment;
    fn gr_jpeg_frame(body: *const u8, n: usize) -> Frame;
    fn gr_jpeg_exif(b: *const u8, n: usize) -> Span;
}

/// 0: the file begins as a JPEG file does. Else why not, as the constants in the Rattle source say.
pub fn open(b: &[u8]) -> u8 {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_jpeg_open(b.as_ptr(), b.len()) }
}

/// The next marker at or behind `from`.
pub fn marker(b: &[u8], from: usize) -> Marker {
    // SAFETY: as above.
    unsafe { gr_jpeg_marker(b.as_ptr(), b.len(), from) }
}

/// The segment whose length is at `pos`. `loose`: a length below 2 is an empty body.
pub fn segment(b: &[u8], pos: usize, loose: bool) -> Segment {
    // SAFETY: as above.
    unsafe { gr_jpeg_segment(b.as_ptr(), b.len(), pos, loose) }
}

/// What the body of a frame header says.
pub fn frame(body: &[u8]) -> Frame {
    // SAFETY: as above.
    unsafe { gr_jpeg_frame(body.as_ptr(), body.len()) }
}

/// Where the EXIF block lies.
pub fn exif(b: &[u8]) -> Option<std::ops::Range<usize>> {
    // SAFETY: as above.
    unsafe { gr_jpeg_exif(b.as_ptr(), b.len()) }.range()
}
