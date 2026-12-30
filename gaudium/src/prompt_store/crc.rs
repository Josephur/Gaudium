//! CRC-32C of a file block, by the processor's instruction where it has one.

use std::sync::OnceLock;

/// CRC-32C (Castagnoli) of `data`, going on from `crc`.
pub(crate) fn crc32c(crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
    if std::is_x86_feature_detected!("sse4.2") {
        // SAFETY: the processor has the instruction.
        return unsafe { crc32c_sse(crc, data) };
    }
    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        static SSE42: OnceLock<bool> = OnceLock::new();
        // SAFETY: CPUID leaf 1 is available on x86-64. Only bit 20 of ECX enables CRC32.
        if *SSE42.get_or_init(|| unsafe { gaudium_prompt_has_sse42() != 0 }) {
            // TODO(rusty-bends-overhaul): CRC32 runs only with SSE4.2 and reads exactly data.len() bytes.
            // SAFETY: the slice lives through the call. The leaf accepts unaligned input.
            return unsafe { gaudium_prompt_crc32c_sse42(crc, data.as_ptr(), data.len()) };
        }
    }
    crc32c_bytes(crc, data)
}

#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse(crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let (words, tail) = data.as_chunks::<8>();
    let mut c = u64::from(!crc);
    for w in words {
        c = _mm_crc32_u64(c, u64::from_le_bytes(*w));
    }
    let mut c = c as u32;
    for &b in tail {
        c = _mm_crc32_u8(c, b);
    }
    !c
}

#[cfg(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
))]
unsafe extern "C" {
    fn gaudium_prompt_has_sse42() -> u32;
    fn gaudium_prompt_crc32c_sse42(crc: u32, data: *const u8, len: usize) -> u32;
}

pub(super) fn crc32c_bytes(crc: u32, data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            (0..8).fold(i as u32, |c, _| {
                (c >> 1) ^ if c & 1 != 0 { 0x82F6_3B78 } else { 0 }
            })
        })
    });
    !data.iter().fold(!crc, |c, &b| {
        (c >> 8) ^ table[((c ^ u32::from(b)) & 255) as usize]
    })
}
