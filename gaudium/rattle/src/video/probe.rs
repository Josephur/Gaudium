//! Safe Rust wrappers for `video/probe.rt` (untrusted container sniffing and pure control-node
//! path/index helpers).

extern "C" {
    fn gr_video_sniff(b: *const u8, n: usize) -> u8;
    fn gr_probe_control_beside(
        card: *const u8,
        n: usize,
        prefix_len: *mut usize,
        digits_len: *mut usize,
    ) -> u8;
    fn gr_probe_control_number(file_name: *const u8, n: usize, out: *mut u32) -> u8;
    fn gr_probe_parse_card_index(s: *const u8, n: usize, out: *mut u32) -> u8;
}

/// Container format sniffed from leading untrusted file bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerKind {
    Unknown,
    Mp4,
    Webm,
}

/// Sniffs untrusted leading bytes as MP4, WebM/Matroska, or unknown/still-image ISOBMFF.
// TODO(rusty-bends-overhaul): reads only `bytes[0..bytes.len()]` and returns `Unknown`, `Mp4`, or `Webm`.
pub fn sniff(bytes: &[u8]) -> ContainerKind {
    // SAFETY: `bytes` is valid for reads of `bytes.len()` bytes.
    match unsafe { gr_video_sniff(bytes.as_ptr(), bytes.len()) } {
        1 => ContainerKind::Mp4,
        2 => ContainerKind::Webm,
        _ => ContainerKind::Unknown,
    }
}

/// Splits a validated Gaudi card device path (`/dev/accel/accelN` or `/dev/hlN`) into
/// `(prefix_len, digits_len)` such that `prefix_len + digits_len == card.len()`.
// TODO(rusty-bends-overhaul): `Some((p, d))` guarantees `p + d == card.len()`, `d >= 1`, and
// `card[p..]` consists solely of ASCII digits.
pub fn control_beside(card: &[u8]) -> Option<(usize, usize)> {
    let mut prefix_len = 0usize;
    let mut digits_len = 0usize;
    // SAFETY: `card` is valid for reads; `prefix_len` and `digits_len` are valid for writes.
    let ok = unsafe {
        gr_probe_control_beside(card.as_ptr(), card.len(), &mut prefix_len, &mut digits_len)
    };
    if ok != 0 {
        debug_assert!(prefix_len.checked_add(digits_len) == Some(card.len()));
        Some((prefix_len, digits_len))
    } else {
        None
    }
}

/// Extracts the trailing `u32` card index after the last `_controlD` separator in a file name.
// TODO(rusty-bends-overhaul): reads only `file_name` and succeeds iff the suffix after the last
// `_controlD` parses as a base-10 `u32` (with optional leading `+`).
pub fn control_number(file_name: &[u8]) -> Option<u32> {
    let mut out = 0u32;
    // SAFETY: `file_name` is valid for reads; `out` is valid for writes.
    let ok = unsafe { gr_probe_control_number(file_name.as_ptr(), file_name.len(), &mut out) };
    (ok != 0).then_some(out)
}

/// Parses an ASCII-trimmed unsigned 32-bit card index string (with optional leading `+`).
// TODO(rusty-bends-overhaul): reads only `s` and rejects overflow above `u32::MAX` or invalid bytes.
pub fn parse_card_index(s: &[u8]) -> Option<u32> {
    let mut out = 0u32;
    // SAFETY: `s` is valid for reads; `out` is valid for writes.
    let ok = unsafe { gr_probe_parse_card_index(s.as_ptr(), s.len(), &mut out) };
    (ok != 0).then_some(out)
}
