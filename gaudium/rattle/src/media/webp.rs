//! The chunks of a WebP file.

/// As `WebpFrame` in `rt/src/media/webp.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub duration: u32,
    pub dispose_to_background: bool,
    pub blend: bool,
    pub has_alpha: bool,
    pub alpha_chunk: bool,
    pub image: bool,
    pub lossless: bool,
    pub present: bool,
    pub alpha_at: usize,
    pub alpha_start: usize,
    pub alpha_len: usize,
    pub image_at: usize,
    pub image_start: usize,
    pub image_end: usize,
}

/// As `WebpLayout` there.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub code: u8,
    pub alpha_flag: bool,
    pub animated: bool,
    pub exif: bool,
    pub width: u32,
    pub height: u32,
    pub n_frames: usize,
    pub data_len: usize,
    pub exif_start: usize,
    pub exif_len: usize,
}

extern "C" {
    fn gr_webp(b: *const u8, n: usize, frames: *mut Frame, room: usize) -> Layout;
}

/// The container and its frames. A still image has one, so the room for more is made only for an animation.
// TODO(rusty-bends-overhaul): no more frames are read than the library counted and had room for.
pub fn layout(b: &[u8]) -> (Layout, Vec<Frame>) {
    let mut frames = Vec::<Frame>::with_capacity(1);
    loop {
        // SAFETY: the library reads `b` and writes no more frames than the capacity, during the call only.
        let layout = unsafe { gr_webp(b.as_ptr(), b.len(), frames.as_mut_ptr(), frames.capacity()) };
        if layout.code != 0 {
            return (layout, Vec::new());
        }
        if layout.n_frames > frames.capacity() {
            frames.reserve(layout.n_frames);
            continue;
        }
        // SAFETY: there was room for all of them, so all of them were written.
        unsafe { frames.set_len(layout.n_frames) };
        return (layout, frames);
    }
}
