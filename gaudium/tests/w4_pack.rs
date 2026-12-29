//! CPU-only contract for the same W4 tile packer source in both Cargo and native OpenRattle.
#[path = "../src/engine/w4/pack/tile.rs"]
mod tile;

use tile::{
    mxfp4_tiled_code_pos, mxfp4_tiled_scale_pos, pack_mxfp4_tile_codes_interleaved,
    pack_mxfp4_tile_codes_interleaved_scalar_from, pack_mxfp4_tile_codes_split_half,
    pack_mxfp4_tile_scales, pack_mxfp4_tile_scales_scalar_from,
};

const GUARD_PRE: u8 = 0x5A;
const GUARD_POST: u8 = 0xC3;
const SRC_GUARD: u8 = 0xA5;
const DIRTY_DST: u8 = 0xEE;
const GUARD_LEN: usize = 32;

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fill_pattern(buf: &mut [u8], seed: usize) {
    for (i, slot) in buf.iter_mut().enumerate() {
        let x = i
            .wrapping_mul(131)
            .wrapping_add(seed.wrapping_mul(17))
            ^ (i >> 3)
            ^ (i >> 7)
            ^ 0x5D;
        *slot = (x & 0xFF) as u8;
    }
}

fn reference_interleaved_codes(src_tile: &[u8], rb: usize) -> Vec<u8> {
    let in_cols = rb * 2;
    let mut out = vec![0u8; 256 * rb];
    for r in 0..256 {
        let w_row = &src_tile[r * rb..(r + 1) * rb];
        for col in 0..in_cols {
            let nib = (w_row[col >> 1] >> (4 * (col & 1))) & 0x0F;
            let (off, sh) = mxfp4_tiled_code_pos(in_cols, 0, col, r);
            out[off] |= nib << sh;
        }
    }
    out
}

fn reference_split_half_codes(src_tile: &[u8], rb: usize) -> Vec<u8> {
    let in_cols = rb * 2;
    let mut out = vec![0u8; 256 * rb];
    for r in 0..256 {
        let w_row = &src_tile[r * rb..(r + 1) * rb];
        for col in 0..in_cols {
            let blk = col >> 5;
            let in_blk = col & 31;
            let byte = w_row[blk * 16 + (in_blk & 15)];
            let nib = if in_blk < 16 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let (off, sh) = mxfp4_tiled_code_pos(in_cols, 0, col, r);
            out[off] |= nib << sh;
        }
    }
    out
}

fn reference_scales(src_tile: &[u8], rs: usize) -> Vec<u8> {
    let mut out = vec![0u8; 256 * rs];
    for r in 0..256 {
        let s_row = &src_tile[r * rs..(r + 1) * rs];
        for b in 0..rs {
            out[mxfp4_tiled_scale_pos(rs, 0, b, r)] = s_row[b];
        }
    }
    out
}

fn check_interleaved_case(rb: usize, src_off: usize, dst_off: usize, digest: &mut u64) {
    let want = 256 * rb;
    let mut src_backing = vec![SRC_GUARD; GUARD_LEN + src_off + want + GUARD_LEN];
    let src_start = GUARD_LEN + src_off;
    fill_pattern(&mut src_backing[src_start..src_start + want], rb * 3 + src_off);
    let src = &src_backing[src_start..src_start + want];

    let mut dst_backing = vec![GUARD_POST; GUARD_LEN + dst_off + want + GUARD_LEN];
    let dst_start = GUARD_LEN + dst_off;
    for b in &mut dst_backing[..dst_start] {
        *b = GUARD_PRE;
    }
    for b in &mut dst_backing[dst_start..dst_start + want] {
        *b = DIRTY_DST;
    }

    pack_mxfp4_tile_codes_interleaved(src, rb, &mut dst_backing[dst_start..dst_start + want])
        .unwrap();

    // Sentinel guard regions must remain untouched.
    assert!(
        dst_backing[..dst_start].iter().all(|&b| b == GUARD_PRE),
        "interleaved pre-guard overwritten for rb={rb} src_off={src_off} dst_off={dst_off}"
    );
    assert!(
        dst_backing[dst_start + want..]
            .iter()
            .all(|&b| b == GUARD_POST),
        "interleaved post-guard overwritten for rb={rb} src_off={src_off} dst_off={dst_off}"
    );

    let got = &dst_backing[dst_start..dst_start + want];
    let mut scalar = vec![DIRTY_DST; want];
    pack_mxfp4_tile_codes_interleaved_scalar_from(src, rb, 0, &mut scalar);
    assert_eq!(
        got,
        scalar.as_slice(),
        "interleaved scalar mismatch for rb={rb} src_off={src_off} dst_off={dst_off}"
    );
    let spec = reference_interleaved_codes(src, rb);
    assert_eq!(
        got,
        spec.as_slice(),
        "interleaved spec mismatch for rb={rb} src_off={src_off} dst_off={dst_off}"
    );
    *digest = fnv1a_update(*digest, got);
}

fn check_split_half_case(rb: usize, src_off: usize, dst_off: usize, digest: &mut u64) {
    let want = 256 * rb;
    let mut src_backing = vec![SRC_GUARD; GUARD_LEN + src_off + want + GUARD_LEN];
    let src_start = GUARD_LEN + src_off;
    fill_pattern(&mut src_backing[src_start..src_start + want], rb * 5 + dst_off);
    let src = &src_backing[src_start..src_start + want];

    let mut dst_backing = vec![GUARD_POST; GUARD_LEN + dst_off + want + GUARD_LEN];
    let dst_start = GUARD_LEN + dst_off;
    for b in &mut dst_backing[..dst_start] {
        *b = GUARD_PRE;
    }
    for b in &mut dst_backing[dst_start..dst_start + want] {
        *b = DIRTY_DST;
    }

    pack_mxfp4_tile_codes_split_half(src, rb, &mut dst_backing[dst_start..dst_start + want])
        .unwrap();

    assert!(
        dst_backing[..dst_start].iter().all(|&b| b == GUARD_PRE),
        "split-half pre-guard overwritten for rb={rb}"
    );
    assert!(
        dst_backing[dst_start + want..]
            .iter()
            .all(|&b| b == GUARD_POST),
        "split-half post-guard overwritten for rb={rb}"
    );

    let got = &dst_backing[dst_start..dst_start + want];
    let spec = reference_split_half_codes(src, rb);
    assert_eq!(
        got,
        spec.as_slice(),
        "split-half spec mismatch for rb={rb} src_off={src_off} dst_off={dst_off}"
    );
    *digest = fnv1a_update(*digest, got);
}

fn check_scale_case(rs: usize, src_off: usize, dst_off: usize, digest: &mut u64) {
    let want = 256 * rs;
    let mut src_backing = vec![SRC_GUARD; GUARD_LEN + src_off + want + GUARD_LEN];
    let src_start = GUARD_LEN + src_off;
    fill_pattern(&mut src_backing[src_start..src_start + want], rs * 7 + src_off);
    let src = &src_backing[src_start..src_start + want];

    let mut dst_backing = vec![GUARD_POST; GUARD_LEN + dst_off + want + GUARD_LEN];
    let dst_start = GUARD_LEN + dst_off;
    for b in &mut dst_backing[..dst_start] {
        *b = GUARD_PRE;
    }
    for b in &mut dst_backing[dst_start..dst_start + want] {
        *b = DIRTY_DST;
    }

    pack_mxfp4_tile_scales(src, rs, &mut dst_backing[dst_start..dst_start + want]).unwrap();

    assert!(
        dst_backing[..dst_start].iter().all(|&b| b == GUARD_PRE),
        "scale pre-guard overwritten for rs={rs} src_off={src_off} dst_off={dst_off}"
    );
    assert!(
        dst_backing[dst_start + want..]
            .iter()
            .all(|&b| b == GUARD_POST),
        "scale post-guard overwritten for rs={rs} src_off={src_off} dst_off={dst_off}"
    );

    let got = &dst_backing[dst_start..dst_start + want];
    let mut scalar = vec![DIRTY_DST; want];
    pack_mxfp4_tile_scales_scalar_from(src, rs, 0, &mut scalar);
    assert_eq!(
        got,
        scalar.as_slice(),
        "scale scalar mismatch for rs={rs} src_off={src_off} dst_off={dst_off}"
    );
    let spec = reference_scales(src, rs);
    assert_eq!(
        got,
        spec.as_slice(),
        "scale spec mismatch for rs={rs} src_off={src_off} dst_off={dst_off}"
    );
    *digest = fnv1a_update(*digest, got);
}

fn check_bounds_and_errors() {
    let overflow_cols = usize::MAX / 256 + 1;
    let mut empty: [u8; 0] = [];
    assert!(pack_mxfp4_tile_codes_interleaved(&[], overflow_cols, &mut empty).is_err());
    assert!(pack_mxfp4_tile_codes_split_half(&[], overflow_cols, &mut empty).is_err());
    assert!(pack_mxfp4_tile_scales(&[], overflow_cols, &mut empty).is_err());

    let src_ok = vec![0x12u8; 256 * 16];
    let mut dst_sentinel = vec![GUARD_PRE; 256 * 16 - 1];
    assert!(pack_mxfp4_tile_codes_interleaved(&src_ok, 16, &mut dst_sentinel).is_err());
    assert!(dst_sentinel.iter().all(|&b| b == GUARD_PRE));
    assert!(pack_mxfp4_tile_codes_split_half(&src_ok, 16, &mut dst_sentinel).is_err());
    assert!(dst_sentinel.iter().all(|&b| b == GUARD_PRE));
    assert!(pack_mxfp4_tile_scales(&src_ok, 16, &mut dst_sentinel).is_err());
    assert!(dst_sentinel.iter().all(|&b| b == GUARD_PRE));

    let src_short = vec![0x34u8; 256 * 16 - 1];
    let mut dst_ok = vec![GUARD_PRE; 256 * 16];
    assert!(pack_mxfp4_tile_codes_interleaved(&src_short, 16, &mut dst_ok).is_err());
    assert!(dst_ok.iter().all(|&b| b == GUARD_PRE));
    assert!(pack_mxfp4_tile_scales(&src_short, 16, &mut dst_ok).is_err());
    assert!(dst_ok.iter().all(|&b| b == GUARD_PRE));

    // Split-half requires whole 32-weight (16-byte) blocks.
    for bad_rb in [1usize, 15, 17, 63] {
        let src = vec![0x56u8; 256 * bad_rb];
        let mut dst = vec![GUARD_PRE; 256 * bad_rb];
        assert!(pack_mxfp4_tile_codes_split_half(&src, bad_rb, &mut dst).is_err());
        assert!(dst.iter().all(|&b| b == GUARD_PRE));
    }
}

fn run_contract() -> u64 {
    let mut digest = 0xcbf2_9ce4_8422_2325u64;

    // Interleaved codes: empty, <16 odd tails, 16-byte strips, 64-byte strips,
    // combined 64+16+odd tails, and real model widths.
    let code_widths = [
        0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 79, 80, 81, 95, 113, 127,
        128, 129, 145, 192, 209, 384,
    ];
    for &rb in &code_widths {
        check_interleaved_case(rb, 0, 0, &mut digest);
        check_interleaved_case(rb, 1, 3, &mut digest);
        check_interleaved_case(rb, 15, 1, &mut digest);
    }
    // Exhaustive 0..16 misalignment sweep on a width that exercises 64-byte strip,
    // 16-byte strip, and odd scalar tail in one call (85 = 64 + 16 + 5).
    for off in 0..16usize {
        check_interleaved_case(85, off, (off * 7 + 3) & 15, &mut digest);
        check_interleaved_case(17, (off * 5 + 1) & 15, off, &mut digest);
    }

    // Split-half (GGUF) codes: every valid multiple of 16, misaligned and with guards.
    for &rb in &[0usize, 16, 32, 48, 64, 80, 128] {
        check_split_half_case(rb, 0, 0, &mut digest);
        check_split_half_case(rb, 3, 11, &mut digest);
    }

    // Scales: empty, <8 odd tails, 8-byte strips, 16-byte SSE2 strips, combined 16+8+odd tails.
    let scale_widths = [
        0usize, 1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 64, 65, 96, 128, 129,
    ];
    for &rs in &scale_widths {
        check_scale_case(rs, 0, 0, &mut digest);
        check_scale_case(rs, 1, 5, &mut digest);
        check_scale_case(rs, 15, 1, &mut digest);
    }
    // Exhaustive 0..16 misalignment sweep on a width exercising 16-byte SSE2 strip + 8-byte strip
    // + odd tail in one call (29 = 16 + 8 + 5).
    for off in 0..16usize {
        check_scale_case(29, off, (off * 11 + 5) & 15, &mut digest);
    }

    // Explicit nibble/byte sentinel patterns (including +0.0, -0.0, 0x0F, 0xF0, 0x5A, 0xA5, 0xFF)
    // across a 64 + 16 + 3 = 83-byte interleaved code tile and 16 + 8 + 3 = 27-byte scale tile.
    for &pat in &[0x00u8, 0xFF, 0x0F, 0xF0, 0x08, 0x80, 0x88, 0x5A, 0xA5] {
        let rb = 83usize;
        let src_c = vec![pat; 256 * rb];
        let mut dst_c = vec![DIRTY_DST; 256 * rb];
        pack_mxfp4_tile_codes_interleaved(&src_c, rb, &mut dst_c).unwrap();
        assert_eq!(dst_c, reference_interleaved_codes(&src_c, rb));
        digest = fnv1a_update(digest, &dst_c);

        let rs = 27usize;
        let src_s = vec![pat; 256 * rs];
        let mut dst_s = vec![DIRTY_DST; 256 * rs];
        pack_mxfp4_tile_scales(&src_s, rs, &mut dst_s).unwrap();
        assert_eq!(dst_s, reference_scales(&src_s, rs));
        digest = fnv1a_update(digest, &dst_s);
    }

    // Asymmetric coordinate-tagged 81-byte code tile (64 + 16 + 1) and 19-byte scale tile
    // where row and column bits are distinct to catch any transpose axis or nibble swap.
    {
        let rb = 81usize;
        let mut src_c = vec![0u8; 256 * rb];
        for r in 0..256 {
            for c in 0..rb {
                let lo = ((r & 0x07) ^ ((c & 0x01) << 3)) as u8;
                let hi = (((c * 3 + (r >> 4)) & 0x0F)) as u8;
                src_c[r * rb + c] = lo | (hi << 4);
            }
        }
        let mut dst_c = vec![DIRTY_DST; 256 * rb];
        pack_mxfp4_tile_codes_interleaved(&src_c, rb, &mut dst_c).unwrap();
        assert_eq!(dst_c, reference_interleaved_codes(&src_c, rb));
        digest = fnv1a_update(digest, &dst_c);

        let rs = 19usize;
        let mut src_s = vec![0u8; 256 * rs];
        for r in 0..256 {
            for b in 0..rs {
                src_s[r * rs + b] = ((r & 0x0F) | ((b & 0x0F) << 4)) as u8;
            }
        }
        let mut dst_s = vec![DIRTY_DST; 256 * rs];
        pack_mxfp4_tile_scales(&src_s, rs, &mut dst_s).unwrap();
        assert_eq!(dst_s, reference_scales(&src_s, rs));
        digest = fnv1a_update(digest, &dst_s);
    }

    check_bounds_and_errors();
    digest
}

const EXPECTED_DIGEST: u64 = 0xa0cd_8aee_9570_cf79;

#[cfg(test)]
#[test]
fn w4_pack() {
    assert_eq!(run_contract(), EXPECTED_DIGEST);
}

#[cfg(not(test))]
fn main() {
    let digest = run_contract();
    assert_eq!(digest, EXPECTED_DIGEST);
    println!("w4_pack passed digest=0x{digest:016x}");
}
