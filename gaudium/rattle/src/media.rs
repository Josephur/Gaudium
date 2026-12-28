//! The heads of the media files that a request carries, read by the library in Rattle (`rt/src/media`): what each
//! says of its size and of where its parts lie. An answer is a flat struct of numbers. A `code` that is not 0 says
//! what is wrong, as the constants beside the struct in the Rattle source name it, and the rest then holds only what
//! the message of that code needs.
pub mod bmp;
pub mod gif;
pub mod jpeg;
pub mod pdf_lex;
pub mod png;
pub mod wav;
pub mod webp;

/// Bytes of the input. `found` 0: there are none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Span {
    found: usize,
    at: usize,
    len: usize,
}

impl Span {
    /// Where the bytes lie, if there are any.
    pub fn range(self) -> Option<std::ops::Range<usize>> {
        (self.found != 0).then(|| self.at..self.at + self.len)
    }
}

extern "C" {
    fn gr_image_sniff(b: *const u8, n: usize) -> u8;
    fn gr_exif_orientation(t: *const u8, n: usize) -> u8;
}

/// The format of an image file by its first bytes: 1 JPEG, 2 PNG, 3 GIF, 4 WebP, 5 BMP, 6 PPM, 0 none of them.
pub fn image_sniff(b: &[u8]) -> u8 {
    // SAFETY: the library reads the slice during the call only.
    unsafe { gr_image_sniff(b.as_ptr(), b.len()) }
}

/// The orientation (1 to 8) that an EXIF block gives, 1 if it gives none.
pub fn exif_orientation(tiff: &[u8]) -> u8 {
    // SAFETY: as above.
    unsafe { gr_exif_orientation(tiff.as_ptr(), tiff.len()) }
}
