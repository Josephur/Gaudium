//! Base64 (RFC 4648), the one encoder and decoder of the crate. Pictures, clips and files arrive in
//! it, megabytes in one string.

#[cfg(feature = "rattle")]
use crate::both::{self, Part};

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const PAD: u8 = 0x80;
const SPACE: u8 = 0x81;
const WRONG: u8 = 0xFF;

/// The value of each character of the standard and the URL-safe alphabet, or what else it is: bit 7
/// is set in none of the 64 values and in all of the others.
const VALUES: [u8; 256] = {
    let mut t = [WRONG; 256];
    let mut i = 0;
    while i < 64 {
        t[LETTERS[i] as usize] = i as u8;
        i += 1;
    }
    (t[b'-' as usize], t[b'_' as usize]) = (62, 63);
    t[b'=' as usize] = PAD;
    let white = b" \n\r\t";
    i = 0;
    while i < white.len() {
        t[white[i] as usize] = SPACE;
        i += 1;
    }
    t
};

/// Encodes `data` in the standard alphabet with `=` padding.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn encode(data: &[u8]) -> String {
    #[cfg(feature = "rattle")]
    return both::run(Part::Base64Encode, data.len(), || encode_in_rust(data), || String::from_utf8(gaudium_rattle::files::base64::encode(data)).expect("ASCII"));
    #[cfg(not(feature = "rattle"))]
    encode_in_rust(data)
}

#[doc(hidden)]
pub fn encode_in_rust(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let at = |i: usize| u32::from(c.get(i).copied().unwrap_or(0));
        let v = at(0) << 16 | at(1) << 8 | at(2);
        for k in 0..4 {
            s.push(if k <= c.len() { LETTERS[(v >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
        }
    }
    s
}

/// Decodes base64: either alphabet, padding optional, ASCII whitespace skipped. `None` for any other
/// character, for one after the padding, and for a last character that carries no byte.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn decode(text: &str) -> Option<Vec<u8>> {
    #[cfg(feature = "rattle")]
    return both::run(Part::Base64Decode, text.len(), || decode_in_rust(text), || gaudium_rattle::files::base64::decode(text.as_bytes()));
    #[cfg(not(feature = "rattle"))]
    decode_in_rust(text)
}

// TODO(rusty-bends-overhaul): decode(encode(d)) = d, and a whole group read at once gives the bytes its
// four characters give one by one.
#[doc(hidden)]
pub fn decode_in_rust(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut rest = text.as_bytes();
    let (mut acc, mut bits, mut ended) = (0u32, 0u32, false);
    loop {
        if bits == 0 && !ended {
            // groups of four letters, until one holds anything else
            let groups = rest.chunks_exact(4);
            let mut read = 0;
            for g in groups {
                let [a, b, c, d] = [g[0], g[1], g[2], g[3]].map(|x| VALUES[usize::from(x)]);
                if (a | b | c | d) & 0x80 != 0 {
                    break;
                }
                let v = u32::from(a) << 18 | u32::from(b) << 12 | u32::from(c) << 6 | u32::from(d);
                out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
                read += 4;
            }
            rest = &rest[read..];
        }
        let Some((&c, after)) = rest.split_first() else {
            // a lone trailing character carries no byte
            return (bits < 6).then_some(out);
        };
        rest = after;
        match VALUES[usize::from(c)] {
            PAD => ended = true,
            SPACE => {}
            v if v < 64 && !ended => {
                acc = acc << 6 | u32::from(v);
                bits += 6;
                if bits >= 8 {
                    bits -= 8;
                    out.push((acc >> bits) as u8);
                }
            }
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_pads() {
        for (d, t) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("hello", "aGVsbG8=")] {
            assert_eq!(encode(d.as_bytes()), t);
        }
    }

    #[test]
    fn it_takes_both_alphabets_and_refuses_garbage() {
        for t in ["aGVsbG8=", "aGVsbG8", "aGVs\nbG8=\r\n", "a GVsbG8=", "aGVsb\tG8 ="] {
            assert_eq!(decode(t).as_deref(), Some(&b"hello"[..]), "{t:?}");
        }
        assert_eq!(decode("-_-_").unwrap(), decode("+/+/").unwrap());
        assert_eq!(decode("").unwrap(), b"");
        for t in ["a", "aGV$", "aG=Vs", "aGVsb", "aGVsbG8=aGVs", "aGVsäaaa"] {
            assert_eq!(decode(t), None, "{t:?}");
        }
    }

    #[test]
    fn what_is_encoded_is_decoded_with_and_without_line_breaks() {
        for n in 0..400usize {
            let data: Vec<u8> = (0..n).map(|i| (i * 37 + i / 7 + 11) as u8).collect();
            let text = encode(&data);
            assert_eq!(decode(&text).unwrap(), data);
            for width in [1, 5, 76] {
                let lines: Vec<&str> = text.as_bytes().chunks(width).map(|l| std::str::from_utf8(l).unwrap()).collect();
                assert_eq!(decode(&lines.join("\r\n")).unwrap(), data, "{n} bytes in lines of {width}");
            }
        }
    }
}
