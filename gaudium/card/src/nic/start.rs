//! The check of an image file with this engine's NIC firmware, before anything loads it.

use super::layout as fw;

/// Is `bytes` an image of this engine's NIC firmware with the interface version it speaks?
pub fn check_image(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() as u64 != fw::IMAGE_BYTES {
        return Err(format!("{} bytes, an engine image has {}", bytes.len(), fw::IMAGE_BYTES));
    }
    let word = |off: usize| u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    for (i, want) in fw::IMAGE_HEADER.iter().enumerate() {
        if word(4 * i) != *want {
            return Err(format!("header word {i} is {:#x}, an engine image has {want:#x}", word(4 * i)));
        }
    }
    let dccm = &bytes[0x2c..0x2c + fw::DCCM_BYTES as usize];
    if dccm.iter().any(|&b| b != 0) {
        return Err("its data-memory part is not all zero (the runtime's canary word must start at zero)".into());
    }
    let t = fw::IMAGE_TAG_OFF as usize;
    let tag = [word(t), word(t + 4), word(t + 8), word(t + 12)];
    if tag[0] != fw::IMAGE_TAG_WORD || tag[3] != !fw::IMAGE_TAG_WORD || tag[1] != fw::MAGIC {
        return Err("it does not carry the tag of this engine's NIC firmware".into());
    }
    if tag[2] != fw::VERSION {
        return Err(format!(
            "it speaks interface version {}, this engine speaks {}: rebuild firmware/nic-core",
            tag[2],
            fw::VERSION
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Vec<u8> {
        let mut b = vec![0u8; fw::IMAGE_BYTES as usize];
        for (i, w) in fw::IMAGE_HEADER.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let t = fw::IMAGE_TAG_OFF as usize;
        for (i, w) in [fw::IMAGE_TAG_WORD, fw::MAGIC, fw::VERSION, !fw::IMAGE_TAG_WORD].iter().enumerate() {
            b[t + 4 * i..t + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_tagged_image_is_accepted() {
        assert_eq!(check_image(&image()), Ok(()));
    }

    #[test]
    fn other_files_are_refused() {
        let good = image();
        assert!(check_image(&good[..good.len() - 1]).unwrap_err().contains("bytes"));
        let mut b = good.clone();
        b[0] ^= 1;
        assert!(check_image(&b).unwrap_err().contains("header word 0"));
        // a stock image: right container, no tag
        let mut b = good.clone();
        let t = fw::IMAGE_TAG_OFF as usize;
        b[t..t + 16].fill(0);
        assert!(check_image(&b).unwrap_err().contains("tag"));
        // our firmware of another interface version
        let mut b = good.clone();
        b[t + 8] = b[t + 8].wrapping_add(1);
        assert!(check_image(&b).unwrap_err().contains("interface version"));
        // a canary that would not start at zero
        let mut b = good;
        b[0x2c] = 1;
        assert!(check_image(&b).unwrap_err().contains("canary"));
    }
}
