//! Base64, both ways.

extern "C" {
    fn gr_base64_encode(data: *const u8, n: usize, out: *mut u8, room: usize);
    fn gr_base64_decode(text: *const u8, n: usize, out: *mut u8, room: usize) -> isize;
}

/// As `gaudium_files::base64::encode`.
pub fn encode(data: &[u8]) -> Vec<u8> {
    let room = data.len().div_ceil(3) * 4;
    let mut out = Vec::with_capacity(room);
    // SAFETY: the library writes all of `room` bytes, for a slice of exactly this length.
    unsafe {
        gr_base64_encode(data.as_ptr(), data.len(), out.as_mut_ptr(), room);
        out.set_len(room);
    }
    out
}

/// As `gaudium_files::base64::decode`.
// TODO(rusty-bends-overhaul): the room is never too small: what is decoded has at most three bytes for each
// four characters begun.
pub fn decode(text: &[u8]) -> Option<Vec<u8>> {
    let room = text.len() / 4 * 3 + 3;
    let mut out = Vec::with_capacity(room);
    // SAFETY: the library writes the bytes it counts, at most `room`.
    unsafe {
        let n = gr_base64_decode(text.as_ptr(), text.len(), out.as_mut_ptr(), room);
        let n = usize::try_from(n).ok()?;
        assert!(n <= room);
        out.set_len(n);
    }
    Some(out)
}
