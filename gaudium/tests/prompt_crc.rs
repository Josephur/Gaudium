//! CPU-only contract for the same prompt store source in both frontends.
#[path = "../src/prompt_store/crc.rs"]
mod crc;

use crc::{crc32c, crc32c_bytes};

#[cfg_attr(test, test)]
fn prompt_crc() {
    assert_eq!(crc32c(0, b""), 0);
    assert_eq!(crc32c(0, b"123456789"), 0xe306_9283);
    assert_eq!(crc32c(0, &[0u8; 32]), 0x8a91_36aa);
    assert_eq!(crc32c(0, &[0xffu8; 32]), 0x62a8_ab43);

    let data: Vec<u8> = (0..264u32).map(|i| (i * 31) as u8).collect();
    for seed in [0, 0xdead_beef, u32::MAX] {
        for offset in 0..8 {
            let bytes = &data[offset..offset + 257];
            let expected = crc32c_bytes(seed, bytes);
            for n in 0..=bytes.len() {
                let first = crc32c(seed, &bytes[..n]);
                assert_eq!(first, crc32c_bytes(seed, &bytes[..n]));
                assert_eq!(crc32c(first, &bytes[n..]), expected);
            }
        }
    }
}

#[cfg(not(test))]
fn main() {
    prompt_crc();
    println!("prompt CRC32C passed");
}
