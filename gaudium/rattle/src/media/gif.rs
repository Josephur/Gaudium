//! The blocks of a GIF file up to the pixels of each image.

/// As `GifScreen` in `rt/src/media/gif.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Screen {
    pub code: u8,
    pub background: u8,
    pub colours: u8,
    pub width: u16,
    pub height: u16,
    pub table: usize,
    pub table_len: usize,
    pub blocks: usize,
}

/// As `GifFrame` there.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub found: u8,
    pub interlaced: bool,
    pub local: u8,
    pub has_transparent: bool,
    pub transparent: u8,
    pub disposal: u8,
    pub code_bits: u8,
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub delay_ms: u32,
    pub table: usize,
    pub table_len: usize,
    pub data: usize,
}

extern "C" {
    fn gr_gif_screen(b: *const u8, n: usize) -> Screen;
    fn gr_gif_frame(b: *const u8, n: usize, from: usize, behind: bool) -> Frame;
    fn gr_gif_delays(b: *const u8, n: usize, from: usize, delays: *mut u32, room: usize) -> Delays;
}

/// As `GifDelays` in `rt/src/media/gif.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Delays {
    more: bool,
    count: usize,
    data: usize,
}

/// How long each image behind the one whose pixels begin at `from` is shown, in milliseconds.
// TODO(rusty-bends-overhaul): no more delays are read than the library counted and had room for (`gr_gif_delays`
// proves `count <= length delays` of the Rattle text).
pub fn delays(b: &[u8], mut from: usize) -> Vec<u32> {
    let (mut all, mut some) = (Vec::new(), [0u32; 64]);
    loop {
        // SAFETY: the library reads the slice and writes no more delays than the room, during the call only.
        let read = unsafe { gr_gif_delays(b.as_ptr(), b.len(), from, some.as_mut_ptr(), some.len()) };
        all.extend_from_slice(&some[..read.count]);
        // an image is found behind the one before it, so reading on comes to an end
        if !read.more || read.count == 0 {
            return all;
        }
        from = read.data;
    }
}

pub fn screen(b: &[u8]) -> Screen {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_gif_screen(b.as_ptr(), b.len()) }
}

/// The next image from `from` on. `behind`: `from` is where the pixels of the image before begin.
pub fn frame(b: &[u8], from: usize, behind: bool) -> Frame {
    // SAFETY: as above.
    unsafe { gr_gif_frame(b.as_ptr(), b.len(), from, behind) }
}
