//! Safe Rust border to `gaudium/rattle/rt/src/tokenizer/` (`mod.rt` and its submodules).
//!
//! Zero upward or model-family dependencies so the `tokenizer` core stays cleanly extractable
//! into a future `gaudium-text` crate.
use std::mem::MaybeUninit;

pub mod bpe;
pub mod char_classes;
pub mod nfc;
pub mod tekken;
pub mod tiktoken;

extern "C" {
    fn gr_utf8_complete_prefix(b: *const u8, n: usize) -> usize;
    fn gr_utf8_lossy_decode(b: *const u8, n: usize, out: *mut u8, out_len: usize) -> usize;
    fn gr_parse_hex_byte_token(s: *const u8, n: usize) -> i32;
}

/// Longest prefix byte length of `bytes` ending on a complete UTF-8 sequence (valid or
/// invalid-but-terminated), holding back only a trailing incomplete multi-byte prefix.
// TODO(rusty-bends-overhaul): returned prefix length is at most `bytes.len()` and never splits
// a valid multi-byte UTF-8 sequence.
#[inline]
pub fn utf8_complete_prefix(bytes: &[u8]) -> usize {
    // SAFETY: `gr_utf8_complete_prefix` only reads `bytes[..bytes.len()]` during the call.
    let k = unsafe { gr_utf8_complete_prefix(bytes.as_ptr(), bytes.len()) };
    assert!(k <= bytes.len(), "utf8_complete_prefix exceeded input length");
    k
}

/// Exact `String::from_utf8_lossy` equivalent backed by proved Rattle UTF-8 validation.
// TODO(rusty-bends-overhaul): output buffer receives valid UTF-8 of length `<= 3 * bytes.len()`
// with every invalid maximal subpart replaced by U+FFFD.
pub fn utf8_lossy_decode(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    const SMALL: usize = 256;
    if bytes.len() <= SMALL {
        let mut buf = [const { MaybeUninit::<u8>::uninit() }; SMALL * 3];
        // SAFETY: `gr_utf8_lossy_decode` reads `bytes` and writes at most `3 * bytes.len()` valid
        // UTF-8 bytes into `buf`.
        let need = unsafe {
            gr_utf8_lossy_decode(bytes.as_ptr(), bytes.len(), buf.as_mut_ptr().cast(), buf.len())
        };
        assert!(need <= buf.len(), "lossy decode exceeded 3x input length");
        // SAFETY: the library wrote valid UTF-8 into `buf[..need]`.
        let slice = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), need) };
        return String::from_utf8(slice.to_vec()).expect("Rattle lossy decode emits valid UTF-8");
    }

    // Reserve 1.5x headroom so even buffers with many invalid bytes finish in one pass.
    let cap = bytes.len().saturating_add(bytes.len() / 2);
    let mut out = Vec::with_capacity(cap);
    // SAFETY: `gr_utf8_lossy_decode` reads `bytes` and writes at most `out.capacity()` bytes.
    let need = unsafe {
        gr_utf8_lossy_decode(bytes.as_ptr(), bytes.len(), out.as_mut_ptr(), out.capacity())
    };
    if need <= out.capacity() {
        unsafe { out.set_len(need) };
        return String::from_utf8(out).expect("Rattle lossy decode emits valid UTF-8");
    }
    out = Vec::with_capacity(need);
    // SAFETY: `out` has capacity `need`; the library writes exactly `need` valid UTF-8 bytes.
    let got = unsafe {
        gr_utf8_lossy_decode(bytes.as_ptr(), bytes.len(), out.as_mut_ptr(), need)
    };
    assert!(got == need, "lossy decode length changed between passes");
    unsafe { out.set_len(got) };
    String::from_utf8(out).expect("Rattle lossy decode emits valid UTF-8")
}

/// Parses `<0xNN>` uppercase hex fallback byte tokens.
#[inline]
pub fn parse_hex_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    // SAFETY: `gr_parse_hex_byte_token` only reads `b[..b.len()]` during the call.
    let v = unsafe { gr_parse_hex_byte_token(b.as_ptr(), b.len()) };
    if (0..=255).contains(&v) { Some(v as u8) } else { None }
}
