//! The chunks of a RIFF / WAVE file.

/// As `Wav` in `rt/src/media/wav.rt`: the samples are `data..end` of the file, `frames` whole frames of them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Wav {
    pub code: u8,
    pub tag: u16,
    pub channels: u16,
    pub bits: u16,
    pub rate: u32,
    pub width: usize,
    pub data: usize,
    pub end: usize,
    pub frames: usize,
}

extern "C" {
    fn gr_wav(b: *const u8, n: usize) -> Wav;
}

pub fn head(b: &[u8]) -> Wav {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_wav(b.as_ptr(), b.len()) }
}
