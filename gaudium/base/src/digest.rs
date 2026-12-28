//! Small non-cryptographic hashes shared across crates.

/// 128-bit digest of a byte string (not cryptographic: it tells engine configurations of one
/// process apart).
pub fn digest128(bytes: &[u8]) -> [u64; 2] {
    let mix = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        x ^ (x >> 33)
    };
    let (mut a, mut b) = (
        0x9E37_79B9_7F4A_7C15u64 ^ bytes.len() as u64,
        0xC2B2_AE3D_27D4_EB4Fu64,
    );
    let (words, rest) = bytes.as_chunks::<8>();
    for w in words {
        let v = u64::from_le_bytes(*w);
        a = mix(a ^ v).wrapping_add(0x632B_E59B_D9B4_E019);
        b = (b.rotate_left(29) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    let mut tail = 0u64;
    for (k, &x) in rest.iter().enumerate() {
        tail |= u64::from(x) << (8 * k);
    }
    a = mix(a ^ tail);
    b = (b.rotate_left(29) ^ tail).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    [mix(a ^ b.rotate_left(17)), mix(b ^ a.rotate_left(41))]
}

// ---- Murmur3 finaliser over Weyl-keyed position counter ----
#[inline]
pub fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}
