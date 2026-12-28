//! Whether a file is a video, by its first bytes. The crate `gaudium-video`, above this one, reads such files and asks
//! this; here it names what a client sent in the place of a picture.

/// How WebM and Matroska files start: the head of EBML.
pub const EBML: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];

/// Whether `bytes` start like a video file: MP4, WebM or Matroska.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn is_video_file(bytes: &[u8]) -> bool {
    #[cfg(feature = "rattle")]
    {
        use gaudium_both::both::{run, Part};
        use gaudium_rattle::video::probe::{sniff, ContainerKind};
        run(Part::VideoContainer, bytes.len(), || is_video_file_in_rust(bytes), || sniff(bytes) != ContainerKind::Unknown)
    }
    #[cfg(not(feature = "rattle"))]
    is_video_file_in_rust(bytes)
}

#[doc(hidden)]
pub fn is_video_file_in_rust(bytes: &[u8]) -> bool {
    let at = |off: usize, sig: &[u8]| bytes.get(off..off + sig.len()) == Some(sig);
    let picture = [b"avif", b"avis", b"heic", b"heix", b"mif1"].iter().any(|k| at(8, *k));
    at(4, b"ftyp") && !picture || at(0, &EBML)
}
