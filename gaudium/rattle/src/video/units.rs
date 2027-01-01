//! Safe Rust wrappers for `video/units.rt`: which units of an H.264 or HEVC stream say that they are damaged.

extern "C" {
    fn gr_video_unit_marked(unit: *const u8, n: usize) -> u8;
    fn gr_video_packet_marked(packet: *const u8, n: usize) -> u8;
}

/// Whether the first bit of a unit is set.
pub fn unit_marked(unit: &[u8]) -> bool {
    // SAFETY: `unit` is valid for reads of `unit.len()` bytes during the call; the library never panics.
    unsafe { gr_video_unit_marked(unit.as_ptr(), unit.len()) != 0 }
}

/// Whether it is set in any unit of an Annex B packet: behind any `0 0 1` in it.
pub fn packet_marked(packet: &[u8]) -> bool {
    // SAFETY: as in `unit_marked`.
    unsafe { gr_video_packet_marked(packet.as_ptr(), packet.len()) != 0 }
}
