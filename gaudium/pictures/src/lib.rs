//! The readers of what a request carries beside its text: sounds (WAV), pictures (JPEG, PNG, GIF, WebP, BMP and PPM)
//! and PDF files. Video files are read by `gaudium-video`, the crate above.

/// The count of the heap that the tests of the PDF reader look at.
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: gaudium_base::heap_meter::Meter = gaudium_base::heap_meter::Meter;

pub mod audio;
pub mod image;
#[cfg(feature = "rattle")]
#[doc(hidden)]
pub mod media_both;
pub mod pdf;
