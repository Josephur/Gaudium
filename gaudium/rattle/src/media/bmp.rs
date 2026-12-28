//! The header of a BMP file.

/// As `BmpHead` in `rt/src/media/bmp.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub code: u8,
    pub top_down: bool,
    pub compression: u8,
    pub samples: u8,
    pub size: u8,
    pub red: u8,
    pub green: u8,
    pub blue: u8,
    pub alpha: u8,
    pub entry_size: u8,
    pub a: u32,
    pub width: u32,
    pub height: u32,
    pub bits: u32,
    pub colours: u32,
    pub data_offset: u32,
    pub end: usize,
    pub after_masks: usize,
}

/// For `Head::alpha`: the pixels have none.
pub const NO_ALPHA: u8 = 255;

extern "C" {
    fn gr_bmp_head(b: *const u8, n: usize) -> Head;
}

pub fn head(b: &[u8]) -> Head {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_bmp_head(b.as_ptr(), b.len()) }
}
