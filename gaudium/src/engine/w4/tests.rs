//! Tests of the 4-bit formats and of their packers.

use super::live::v2_row_base_exp;
use crate::decisions::V2_W2_PAIR_MIN_ROWS;
use super::*;
use crate::gguf::{dequant::decode_blocks, types::GgmlType};

/// Exhaustive bit-for-bit proof over all 16 E2M1 codes x all 256 UE8M0 scales (4,096 pairs):
/// our integer BF16 bit construction matches the plain IEEE-754 `f32` multiply + RNE cast
/// bit-for-bit, including `+0.0`, `-0.0`, subnormals (`scale = 0`, `(1, 0.5)`), `±Inf`
/// overflow (`scale >= 252`), and reserved `scale = 255` -> canonical qNaN (`0x7FC0`).
#[test]
fn mxfp4_bit_exact_for_all_16_codes_and_all_256_scales() {
    for scale in 0u8..=255 {
        for code in 0u8..16 {
            let f = mxfp4_value_f32(code, scale);
            let ref_bf16 = if f.is_nan() {
                MXFP4_QNAN_BF16_BITS
            } else {
                f32_to_bf16_rne(f)
            };
            let got_bf16 = mxfp4_value_bf16_bits(code, scale);
            assert_eq!(
                got_bf16, ref_bf16,
                "mismatch at code={code} scale={scale}: f32={f:e} (0x{:08x}) got=0x{got_bf16:04x} want=0x{ref_bf16:04x}",
                f.to_bits()
            );
            // Every non-NaN MXFP4 value is exact in BF16 (lower 16 bits of IEEE f32 are 0).
            if scale < 255 {
                assert_eq!(
                    f.to_bits() & 0xFFFF,
                    0,
                    "code={code} scale={scale} should be exact in BF16, got 0x{:08x}",
                    f.to_bits()
                );
            }
        }
    }
    // Spot-check critical boundary cases explicitly.
    // +0.0 and -0.0
    assert_eq!(mxfp4_value_bf16_bits(0, 127), 0x0000);
    assert_eq!(mxfp4_value_bf16_bits(8, 127), 0x8000);
    assert_eq!(mxfp4_value_bf16_bits(0, 0), 0x0000);
    assert_eq!(mxfp4_value_bf16_bits(8, 0), 0x8000);
    // Subnormals at scale = 0 (2^-127) and scale = 1 (2^-126)
    assert_eq!(mxfp4_value_bf16_bits(1, 0), 0x0020); // +0.5 * 2^-127 = 2^-128
    assert_eq!(mxfp4_value_bf16_bits(9, 0), 0x8020); // -2^-128
    assert_eq!(mxfp4_value_bf16_bits(2, 0), 0x0040); // +2^-127
    assert_eq!(mxfp4_value_bf16_bits(3, 0), 0x0060); // +1.5 * 2^-127
    assert_eq!(mxfp4_value_bf16_bits(4, 0), 0x0080); // +2^-126 (normal!)
    assert_eq!(mxfp4_value_bf16_bits(1, 1), 0x0040); // +0.5 * 2^-126 = 2^-127
    // Small real Mistral 5 Nano scale (scale = 80 -> 2^-47, underflows FP16!)
    assert_eq!(mxfp4_value_bf16_bits(2, 80), 80u16 << 7);
    assert_eq!(mxfp4_value_bf16_bits(15, 80), 0x8000 | (82u16 << 7) | 0x0040);
    // Overflow at scale = 254 (2^127)
    assert_eq!(mxfp4_value_bf16_bits(3, 254), 0x7F40); // +1.5 * 2^127 (finite)
    assert_eq!(mxfp4_value_bf16_bits(4, 254), 0x7F80); // +2.0 * 2^127 = +Inf
    assert_eq!(mxfp4_value_bf16_bits(12, 254), 0xFF80); // -2.0 * 2^127 = -Inf
    // Reserved scale = 255 -> NaN for ALL 16 codes, including +0.0 and -0.0
    for code in 0u8..16 {
        assert_eq!(mxfp4_value_bf16_bits(code, 255), MXFP4_QNAN_BF16_BITS);
    }
}

/// Explicit proof of OCP MX / Mistral safetensors nibble order: byte `j` holds even element
/// `2*j` in its low nibble (`bits 0..3`) and odd element `2*j + 1` in its high nibble
/// (`bits 4..7`).
#[test]
fn mxfp4_safetensors_nibble_order_low_is_even_high_is_odd() {
    // 32 elements = 16 bytes, scale = 127 (2^0 = 1.0).
    // Put code 2 (+1.0) in every even column and code 7 (+6.0) in every odd column:
    // byte = lo | (hi << 4) = 0x2 | (0x7 << 4) = 0x72.
    let codes = [0x72u8; 16];
    let scales = [127u8; 1];
    let mut out = [0.0f32; 32];
    decode_mxfp4_row_f32(&codes, &scales, NibbleOrder::Interleaved, &mut out).unwrap();
    for j in 0..16 {
        assert_eq!(out[2 * j], 1.0, "even col {} must come from low nibble", 2 * j);
        assert_eq!(out[2 * j + 1], 6.0, "odd col {} must come from high nibble", 2 * j + 1);
    }
    // Asymmetric byte 0xF1: low = 1 (+0.5), high = 15 (-6.0).
    let mut codes2 = [0u8; 16];
    codes2[0] = 0xF1;
    codes2[1] = 0x85; // low = 5 (+3.0), high = 8 (-0.0)
    decode_mxfp4_row_f32(&codes2, &scales, NibbleOrder::Interleaved, &mut out).unwrap();
    assert_eq!(out[0].to_bits(), 0.5f32.to_bits());
    assert_eq!(out[1].to_bits(), (-6.0f32).to_bits());
    assert_eq!(out[2].to_bits(), 3.0f32.to_bits());
    assert_eq!(out[3].to_bits(), (-0.0f32).to_bits());
    // Prove swapped nibble interpretation disagrees.
    assert_ne!(out[0], -6.0);
    assert_ne!(out[1], 0.5);
}

/// Writes a minimal safetensors file with per-expert MXFP4 tensors, loads it through
/// `pack_mxfp4_safetensors_experts`, unpacks with `unpack_tiled_mxfp4_to_kn_bf16`, and proves
/// bit-for-bit equality against `decode_mxfp4_row_bf16` for every `(expert, row, col)`.
#[test]
fn safetensors_mxfp4_loader_and_tiled_packer_roundtrip_bit_exact() {
    let dir = std::env::temp_dir().join(format!(
        "gaudium_w4_mxfp4_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (experts, out_rows, in_cols) = (2usize, 256usize, 64usize);
    let rb = in_cols / 2;
    let rs = in_cols / 32;
    let mut raw_codes = vec![vec![0u8; out_rows * rb]; experts];
    let mut raw_scales = vec![vec![0u8; out_rows * rs]; experts];
    for e in 0..experts {
        for r in 0..out_rows {
            for cp in 0..rb {
                // Cover all 16 codes in both low and high nibbles.
                let lo = ((e * 7 + r + 2 * cp) & 0xF) as u8;
                let hi = ((e * 11 + r * 3 + 2 * cp + 1) & 0xF) as u8;
                raw_codes[e][r * rb + cp] = lo | (hi << 4);
            }
            for b in 0..rs {
                // Cover all 256 scale values across the 256 rows (including 0, 80, 127, 254, 255).
                raw_scales[e][r * rs + b] = ((r + e * 37 + b * 13) & 0xFF) as u8;
            }
        }
    }

    // Build a valid safetensors file on disk.
    let mut payload = Vec::new();
    let mut entries = Vec::new();
    for e in 0..experts {
        for (suffix, bytes, shape) in [
            ("weight", &raw_codes[e], [out_rows, rb]),
            ("weight_scale", &raw_scales[e], [out_rows, rs]),
        ] {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            entries.push(format!(
                "\"layers.5.experts.{e}.w1.{suffix}\":{{\"dtype\":\"U8\",\"shape\":[{},{}],\"data_offsets\":[{start},{end}]}}",
                shape[0], shape[1]
            ));
        }
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    file_bytes.extend_from_slice(&payload);
    std::fs::write(dir.join("model.safetensors"), &file_bytes).unwrap();

    let store = SafetensorsStore::open(&dir).unwrap();
    let (packed_c, packed_s, ext) =
        pack_mxfp4_safetensors_experts(&store, experts, out_rows, in_cols, |e| {
            (
                format!("layers.5.experts.{e}.w1.weight"),
                format!("layers.5.experts.{e}.w1.weight_scale"),
            )
        })
        .unwrap();
    assert_eq!(ext.code_dims, [256, 32, 1, 2]);
    assert_eq!(ext.scale_dims, [256, 2, 1, 2]);
    assert_eq!(packed_c.len(), experts * out_rows * rb);
    assert_eq!(packed_s.len(), experts * out_rows * rs);

    for e in 0..experts {
        let kn = unpack_tiled_mxfp4_to_kn_bf16(&packed_c, &packed_s, ext, e).unwrap();
        let mut row_ref = vec![0u16; in_cols];
        for r in 0..out_rows {
            decode_mxfp4_row_bf16(
                &raw_codes[e][r * rb..(r + 1) * rb],
                &raw_scales[e][r * rs..(r + 1) * rs],
                NibbleOrder::Interleaved,
                &mut row_ref,
            )
            .unwrap();
            for col in 0..in_cols {
                assert_eq!(
                    kn[col * out_rows + r],
                    row_ref[col],
                    "expert {e} row {r} col {col} mismatch"
                );
            }
        }
    }

    // Wrong shape is refused fail-closed.
    assert!(
        pack_mxfp4_safetensors_experts(&store, experts, out_rows, in_cols + 32, |e| (
            format!("layers.5.experts.{e}.w1.weight"),
            format!("layers.5.experts.{e}.w1.weight_scale"),
        ))
        .is_err()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// GGUF `MXFP4` blocks pack into the exact same tiled HBM format and decode identically to
/// `gguf::dequant::decode_blocks(GgmlType::MXFP4, ...)`.
#[test]
fn gguf_mxfp4_shares_the_same_tiled_layout() {
    let (out_rows, in_cols) = (256usize, 64usize);
    let rs = in_cols / 32;
    let mut gguf = vec![0u8; out_rows * rs * 17];
    for r in 0..out_rows {
        for b in 0..rs {
            let dst = &mut gguf[(r * rs + b) * 17..(r * rs + b + 1) * 17];
            // Normal UE8M0 scales (avoiding 255 and code 8 which GGUF maps to +0.0).
            dst[0] = 100 + ((r + b * 7) % 40) as u8;
            for j in 0..16 {
                let lo = ((r + j + b) % 7) as u8;
                let hi = (9 + ((r + j * 3) % 7)) as u8;
                dst[1 + j] = lo | (hi << 4);
            }
        }
    }
    let ext = W4Format::MXFP4
        .tiled_extents(out_rows as u64, in_cols as u64, 1)
        .unwrap();
    let mut dst_c = vec![0u8; ext.code_bytes as usize];
    let mut dst_s = vec![0u8; ext.scale_bytes as usize];
    pack_mxfp4_gguf_expert_into(&gguf, out_rows, in_cols, &mut dst_c, &mut dst_s).unwrap();
    let kn = unpack_tiled_mxfp4_to_kn_bf16(&dst_c, &dst_s, ext, 0).unwrap();

    let mut gguf_ref = vec![0.0f32; out_rows * in_cols];
    decode_blocks(GgmlType::MXFP4, &gguf, &mut gguf_ref).unwrap();
    for r in 0..out_rows {
        for col in 0..in_cols {
            let want = f32_to_bf16_rne(gguf_ref[r * in_cols + col]);
            assert_eq!(kn[col * out_rows + r], want, "row {r} col {col}");
        }
    }
}

/// Memory plan conservation for both NemoChonk Nano (29 MoE layers on 1 card) and Flash
/// (37 MoE layers across 4 cards), plus shared NVFP4/MXFP4 extent checks.
#[test]
fn memory_plan_counts_packed_codes_scales_and_bounded_scratch() {
    // Shared NVFP4 (Inkling 2) and MXFP4 (NemoChonk) format descriptors.
    let nv = W4Format::NVFP4.tiled_extents_with_tiles(9, 2304, 128).unwrap();
    assert_eq!(nv.code_dims, [256, 1152, 9, 128]);
    assert_eq!(nv.scale_dims, [256, 144, 9, 128]);
    assert_eq!(nv.scale_elem_bytes, 2);

    // Nano: E=512, latent=768, hidden=4096, 29 MoE layers (28 trunk + 1 MTP).
    let nano_w1 = Mxfp4MemoryPlan::plan(4096, 768, 512, 0, 2).unwrap();
    let nano_w2 = Mxfp4MemoryPlan::plan(768, 4096, 512, 0, 2).unwrap();
    let nano_layer = nano_w1.combine(nano_w2, true).unwrap();
    // 1.5 GiB codes + 96 MiB scales = 1,711,276,032 B per layer; 29 layers = 46.22 GiB packed.
    assert_eq!(nano_layer.packed_code_bytes, 512 * (4096 * 384 + 768 * 2048));
    assert_eq!(nano_layer.packed_scale_bytes, 512 * (4096 * 24 + 768 * 128));
    assert_eq!(nano_layer.full_bf16_bytes, 512 * 2 * (4096 * 768 * 2));
    let nano_29_packed = nano_layer.total_bytes * 29;
    let nano_29_bf16 = nano_layer.full_bf16_bytes * 29;
    assert!(nano_29_packed < (47u64 << 30), "Nano 29 MoE layers packed must fit one card");
    assert!(nano_29_bf16 > (170u64 << 30), "Expanding all Nano experts to BF16 does not fit");

    // Flash: E=512, latent=1536, hidden=7168, 37 MoE layers (36 trunk + 1 MTP).
    let flash_w1 = Mxfp4MemoryPlan::plan(7168, 1536, 512, 2, 2).unwrap();
    let flash_w2 = Mxfp4MemoryPlan::plan(1536, 7168, 512, 2, 2).unwrap();
    let flash_layer = flash_w1.combine(flash_w2, true).unwrap();
    assert_eq!(flash_layer.unpacked_scratch_bytes, 2 * 7168 * 1536 * 2); // 42 MiB (fits 48 MiB SRAM!)
    assert!(flash_layer.unpacked_scratch_bytes <= (48u64 << 20));
    let flash_packed_per_card = (flash_layer.packed_code_bytes + flash_layer.packed_scale_bytes) * 10;
    assert!(flash_packed_per_card < (60u64 << 30), "10 Flash MoE layers fit one 96 GiB card");
}

/// Cache-blocked zero-RMW `pack_mxfp4_tile_{codes,scales}` matches the naive per-nibble
/// specification bit-for-bit across aligned and tail widths, even into dirty buffers.
#[test]
fn fast_tile_mxfp4_packer_matches_scalar_reference_bit_for_bit() {
    for &(out_rows, in_cols) in &[
        (256usize, 32usize),
        (512, 96),
        (256, 224),
        (256, 544),
        (512, 768),
        (256, 1536),
    ] {
        let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1).unwrap();
        let (rb, rs, tiles) = (ext.inner_cols as usize, ext.nblk as usize, ext.tiles as usize);
        let src_c: Vec<u8> = (0..out_rows * rb)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let src_s: Vec<u8> = (0..out_rows * rs)
            .map(|i| ((i.wrapping_mul(37) ^ 0xA3) & 0xFF) as u8)
            .collect();

        for order in [NibbleOrder::Interleaved, NibbleOrder::SplitHalf] {
            let mut ref_c = vec![0u8; ext.code_bytes as usize];
            let mut ref_s = vec![0u8; ext.scale_bytes as usize];
            for tt in 0..tiles {
                for r in 0..256 {
                    let sr = tt * 256 + r;
                    let w_row = &src_c[sr * rb..(sr + 1) * rb];
                    let s_row = &src_s[sr * rs..(sr + 1) * rs];
                    for col in 0..in_cols {
                        let nib = extract_mxfp4_nibble(w_row, col, order);
                        let (off, sh) = mxfp4_tiled_code_pos(in_cols, tt, col, r);
                        ref_c[off] |= nib << sh;
                    }
                    for b in 0..rs {
                        ref_s[mxfp4_tiled_scale_pos(rs, tt, b, r)] = s_row[b];
                    }
                }
            }
            // Pre-fill destination with 0xEE garbage to prove zero pre-zeroing dependency.
            let mut got_c = vec![0xEEu8; ext.code_bytes as usize];
            let mut got_s = vec![0xEEu8; ext.scale_bytes as usize];
            pack_mxfp4_expert_into(&src_c, &src_s, out_rows, in_cols, order, &mut got_c, &mut got_s)
                .unwrap();
            assert_eq!(got_c, ref_c, "codes mismatch for [{out_rows}, {in_cols}] {order:?}");
            assert_eq!(got_s, ref_s, "scales mismatch for [{out_rows}, {in_cols}] {order:?}");
        }
    }
}

/// Proves load-time dead-channel scanning and live `w1`/`w2` packing match full uncompacted
/// decode bit-for-bit on every live channel across 0%, 50%, 75%, odd-count, all-dead,
/// empty-32-block, and `scale >= 253` fail-safe cases.
#[test]
fn mxfp4_live_channel_scan_and_pack_roundtrip_is_exact() {
    let (d_exp, d_lat) = (512usize, 256usize);
    let (rb1, rs1) = (d_lat / 2, d_lat / 32);
    let (rb2, rs2) = (d_exp / 2, d_exp / 32);

    // Case 1: mixed dead channels (w2-dead, w1-dead, -0.0 code 8 treated as dead, empty 32-block,
    // odd live count = 259 spanning 2 tiles).
    let mut w1_c = vec![0x80u8; d_exp * rb1]; // all +0.0 / -0.0 initially
    let mut w1_s = vec![0u8; d_exp * rs1];
    let mut w2_c = vec![0x08u8; d_lat * rb2]; // all -0.0 / +0.0 initially
    let mut w2_s = vec![0u8; d_lat * rs2];
    for r in 0..d_exp {
        for b in 0..rs1 {
            w1_s[r * rs1 + b] = 80 + ((r + b * 7) % 50) as u8;
        }
    }
    for r in 0..d_lat {
        for b in 0..rs2 {
            w2_s[r * rs2 + b] = 90 + ((r + b * 11) % 45) as u8;
        }
    }

    // Choose 259 live channels (leaving block 0 completely empty, block 1 with 1 col, etc.)
    let mut expected_live: Vec<u16> = Vec::new();
    expected_live.push(35); // block 1: 1 col (odd)
    for j in 64..67 {
        expected_live.push(j); // block 2: 3 cols
    }
    for j in 96..351 {
        expected_live.push(j); // 255 cols -> total 259 cols!
    }
    for &j_u16 in &expected_live {
        let j = j_u16 as usize;
        for cp in 0..rb1 {
            let lo = ((j + cp * 3) & 15) as u8;
            let hi = ((j * 5 + cp + 1) & 15) as u8;
            w1_c[j * rb1 + cp] = lo | (hi << 4);
        }
        // Ensure at least one non-zero nibble in w1[j] and w2[:, j].
        w1_c[j * rb1] = 0x21;
        for r in 0..d_lat {
            let code = if r == 0 { 3 } else { ((r + j * 7) & 15) as u8 };
            let dst = &mut w2_c[r * rb2 + (j >> 1)];
            if (j & 1) == 0 {
                *dst = (*dst & 0xF0) | code;
            } else {
                *dst = (*dst & 0x0F) | (code << 4);
            }
        }
    }
    // Also put a w1-only-nonzero channel (w2 all zero) and a w2-only-nonzero channel (w1 all zero):
    // BOTH must be marked dead!
    w1_c[5 * rb1] = 0x55; // j=5: w1 non-zero, w2 dead
    w2_c[10 * rb2 + 3] = 0x30; // j=7: w2 non-zero, w1 dead

    let scan = scan_mxfp4_live_expert(
        &w1_c,
        &w1_s,
        &w2_c,
        &w2_s,
        d_exp,
        d_lat,
        NibbleOrder::Interleaved,
    )
    .unwrap();
    assert_eq!(scan.live_j, expected_live);
    assert_eq!(scan.tiles_live, 2);
    assert_eq!(scan.pairs_live, 130); // ceil(259/2)
    assert!(scan.w1_scales_normal && scan.w2_scales_normal);
    assert_eq!(scan.blk_off[0], 0);
    assert_eq!(scan.blk_off[1], 0); // block 0 empty!
    assert_eq!(scan.blk_off[2], 1); // block 1 has 1 col
    assert_eq!(scan.blk_off[3], 4); // block 2 has 3 cols
    assert_eq!(scan.blk_off[rs2], 259);

    // Pack live w1 and verify every live entry matches decode_mxfp4_row_bf16 bit-for-bit,
    // and every padding row 259..512 decodes to +0.0!
    let mut w1_dst_c = vec![0u8; 256 * rb1 * scan.tiles_live as usize];
    let mut w1_dst_s = vec![0u8; 256 * rs1 * scan.tiles_live as usize];
    pack_mxfp4_live_w1_into(
        &w1_c,
        &w1_s,
        d_exp,
        d_lat,
        &scan.live_j,
        NibbleOrder::Interleaved,
        &mut w1_dst_c,
        &mut w1_dst_s,
    )
    .unwrap();
    let w1_ext = W4Format::MXFP4
        .tiled_extents((scan.tiles_live * 256) as u64, d_lat as u64, 1)
        .unwrap();
    let w1_kn = unpack_tiled_mxfp4_to_kn_bf16(&w1_dst_c, &w1_dst_s, w1_ext, 0).unwrap();
    let mut row_ref = vec![0u16; d_lat];
    for (lc, &j_u16) in scan.live_j.iter().enumerate() {
        let j = j_u16 as usize;
        decode_mxfp4_row_bf16(
            &w1_c[j * rb1..(j + 1) * rb1],
            &w1_s[j * rs1..(j + 1) * rs1],
            NibbleOrder::Interleaved,
            &mut row_ref,
        )
        .unwrap();
        for col in 0..d_lat {
            assert_eq!(w1_kn[col * 512 + lc], row_ref[col], "w1 live lc={lc} col={col}");
        }
    }
    for pad_r in scan.live_j.len()..512 {
        for col in 0..d_lat {
            assert_eq!(w1_kn[col * 512 + pad_r], 0x0000, "w1 pad row {pad_r} must be +0.0");
        }
    }

    // Pack live w2 tile 0 and verify every live (row, lc) decodes identically to raw w2!
    let mut w2_dst_c = vec![0u8; 256 * scan.pairs_live as usize];
    let mut w2_dst_s = vec![0u8; 256 * rs2];
    pack_mxfp4_live_w2_tile_into(
        &w2_c,
        &w2_s,
        d_lat,
        d_exp,
        0,
        &scan.live_j,
        NibbleOrder::Interleaved,
        &mut w2_dst_c,
        &mut w2_dst_s,
    )
    .unwrap();
    for b in 0..rs2 {
        let c0 = scan.blk_off[b] as usize;
        let c1 = scan.blk_off[b + 1] as usize;
        for lc in c0..c1 {
            let j = scan.live_j[lc] as usize;
            assert_eq!(j / 32, b);
            let p = lc >> 1;
            let half = 128 * (lc & 1);
            for r in 0..256 {
                let byte = w2_dst_c[p * 256 + half + (r >> 1)];
                let got_nib = (byte >> (4 * (r & 1))) & 15;
                let want_nib = extract_mxfp4_nibble(
                    &w2_c[r * rb2..(r + 1) * rb2],
                    j,
                    NibbleOrder::Interleaved,
                );
                assert_eq!(got_nib, want_nib, "w2 nibble r={r} lc={lc}");
                assert_eq!(w2_dst_s[b * 256 + r], w2_s[r * rs2 + b]);
            }
        }
    }

    // Case 2: fail-safe when any scale is >= 253 (could be Inf/NaN): keeps ALL d_exp channels!
    w2_s[0] = 255;
    let safe_scan = scan_mxfp4_live_expert(
        &w1_c,
        &w1_s,
        &w2_c,
        &w2_s,
        d_exp,
        d_lat,
        NibbleOrder::Interleaved,
    )
    .unwrap();
    assert_eq!(safe_scan.live_j.len(), d_exp);
    assert!(!safe_scan.w2_scales_normal);

    // Case 3: round_d_exp_live checks (Flash L05, L12, L16, odd >16 rounding).
    assert_eq!(round_d_exp_live(0, 7168), 256);
    assert_eq!(round_d_exp_live(2048, 7168), 2048); // 8 tiles -> p_w1=1, p_w2=1
    assert_eq!(round_d_exp_live(2816, 7168), 2816); // 11 tiles -> p_w1=1
    assert_eq!(round_d_exp_live(4097, 7168), 4608); // 17 tiles -> rounded to even 18 tiles!
    assert_eq!(round_d_exp_live(4975, 7168), 5120); // 20 tiles (Flash L05!)
    assert_eq!(round_d_exp_live(7168, 7168), 7168);
}

/// Proves `pack_mxfp4_v2_fp8_expert` (Pass 4b) reconstructs every surviving MXFP4 weight
/// bit-exact via `e4m3_to_f32(lut[code].saturating_sub(dist_shift)) * bf16(R)`, ignores
/// all-zero 32-blocks with stale high scales, carries `>10`-octave `w2` blocks losslessly
/// in `w2_ovf_by_c128` (0 weights lost!), and refuses `w1` span `> 10`, NaN scale 255, and
/// `d_exp > V2_MAX_RELU2_DIM`.
#[test]
fn mxfp4_v2_fp8_pack_reconstructs_weights_exactly() {
    let (d_exp, d_lat) = (512usize, 512usize);
    let (rb1, rs1) = (d_lat / 2, d_lat / 32);
    let (rb2, rs2) = (d_exp / 2, d_exp / 32);
    let mut w1_c = vec![0u8; d_exp * rb1];
    let mut w1_s = vec![127u8; d_exp * rs1]; // stale high scale on zero blocks!
    let mut w2_c = vec![0u8; d_lat * rb2];
    let mut w2_s = vec![127u8; d_lat * rs2];
    let mut live_j: Vec<u16> = Vec::new();
    for j in 0..32u16 {
        live_j.push(j);
    }
    for j in 64..295u16 {
        live_j.push(j); // 32 + 231 = 263 live; last blk has 7 -> padded to 8 -> l_live4 = 264
    }
    for (idx, &j_u16) in live_j.iter().enumerate() {
        let j = j_u16 as usize;
        for b in 0..rs1 {
            w1_s[j * rs1 + b] = if idx == 0 && b == 0 { 127 } else { 114 + ((j + b) % 11) as u8 };
        }
        for cp in 0..rb1 {
            if idx == 0 && cp < 16 {
                // Block 0 all-zero with stale scale=127 must NOT inflate e_base!
                w1_c[j * rb1 + cp] = 0;
                continue;
            }
            let lo = ((j + cp * 3) & 15) as u8;
            let hi = ((j * 5 + cp + 1) & 15) as u8;
            w1_c[j * rb1 + cp] = lo | (hi << 4);
        }
        for n in 0..d_lat {
            let code = if n == 0 { 2 } else { ((n + j * 7) & 15) as u8 };
            let dst = &mut w2_c[n * rb2 + (j >> 1)];
            if (j & 1) == 0 {
                *dst = (*dst & 0xF0) | code;
            } else {
                *dst = (*dst & 0x0F) | (code << 4);
            }
        }
    }
    for n in 0..d_lat {
        for b in 0..rs2 {
            w2_s[n * rs2 + b] = if n == 5 && b == 0 { 110 } else { 114 + ((n + b) % 11) as u8 };
        }
    }
    let (scan_l4, scan_ovf) = compute_v2_l_live4_and_ovf_count(
        &w2_c, &w2_s, d_exp, d_lat, &live_j, NibbleOrder::Interleaved,
    );
    let packed = pack_mxfp4_v2_fp8_expert(
        &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &live_j, NibbleOrder::Interleaved,
    )
    .unwrap();
    assert_eq!(packed.l_live4, 264);
    assert_eq!(packed.l_live4, scan_l4);
    assert_eq!(packed.l_pad, 512);
    assert_eq!(packed.tiles_w1, 2);
    assert_eq!(packed.w2_pairs, 132);
    assert_eq!(packed.w2_ovf_blks, 1);
    let packed_ovf_cnt: u32 = packed.w2_ovf_by_c128.iter().map(|v| v.len() as u32).sum();
    assert_eq!(packed_ovf_cnt, scan_ovf);
    assert!(packed_ovf_cnt >= 1);

    // Exact 3-op FP8-143 LUT matching v2_mxfp4_deq_fp8_gaudi2.c (exponents 11..14)!
    let (w1, w2) = packed.expand_kn().unwrap();
    assert_eq!(packed.expand_kn().unwrap(), (w1.clone(), w2.clone()));
    assert!(w2[263 * d_lat..].iter().all(|&v| v == 0));
    let lut_fp8 = |c: u8| -> u8 {
        let mag = c & 7;
        if mag == 0 {
            return 0;
        }
        let sign = (c & 8) << 4;
        let nz = if mag == 1 { 0x58 } else { (mag << 2) + 0x58 };
        sign | nz
    };
    for (r_new, &j_u16) in live_j.iter().enumerate() {
        let r_orig = j_u16 as usize;
        let ti = r_new / 256;
        let rl = r_new % 256;
        let r1 = f32::from_bits(u32::from(packed.w1_r1_scale[ti * 256 + rl]) << 16);
        for k in 0..d_lat {
            let b = k / 32;
            let ds = packed.w1_dshifts[(ti * rs1 + b) * 256 + rl];
            let byte = packed.w1_codes_fp8[(ti * rb1 + (k >> 1)) * 256 + 128 * (k & 1) + (rl >> 1)];
            let code = (byte >> (4 * (rl & 1))) & 15;
            let fp8 = lut_fp8(code).saturating_sub(ds);
            assert_eq!(w1[k * 512 + r_new], fp8);
            let r2 = f32::from_bits(u32::from(packed.w2_r2_scale[k]) << 16);
            let raw = extract_mxfp4_nibble(&w2_c[k * rb2..(k+1) * rb2], r_orig, NibbleOrder::Interleaved);
            let expected = mxfp4_value_f32(raw, w2_s[k * rs2 + r_orig / 32]);
            let residual: f32 = packed.w2_ovf_by_c128[k / 128].iter()
                .filter(|v| v.local_n == (k % 128) as i32 && v.ti * 4 + v.q == (r_new / 64) as i32)
                .map(|v| v.w64[r_new % 64]).sum();
            assert_eq!(e4m3_to_f32(w2[r_new * d_lat + k]) * r2 + residual, expected);
            let got = e4m3_to_f32(fp8) * r1;
            let orig_code = extract_mxfp4_nibble(&w1_c[r_orig * rb1..(r_orig + 1) * rb1], k, NibbleOrder::Interleaved);
            let want = mxfp4_value_f32(orig_code, w1_s[r_orig * rs1 + b]);
            assert_eq!(got, want, "w1 r_new={r_new} k={k}: got {got} want {want}");
        }
    }
    // w1 span > 10 on a non-zero block is refused!
    w1_s[live_j[1] as usize * rs1 + 7] = 100;
    assert!(pack_mxfp4_v2_fp8_expert(
        &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &live_j, NibbleOrder::Interleaved,
    ).is_err());
    // Reserved scale 255 is refused cleanly.
    w1_s[0] = 255;
    assert!(pack_mxfp4_v2_fp8_expert(
        &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &live_j, NibbleOrder::Interleaved,
    ).is_err());
    // d_exp > V2_MAX_RELU2_DIM (8192) is refused before launch.
    assert!(pack_mxfp4_v2_fp8_expert(
        &[], &[], &[], &[], 8448, 256, &[], NibbleOrder::Interleaved,
    ).is_err());
}

#[test]
fn mxfp4_v2_fp8_fast_pack_matches_naive_reference_all_edge_cases() {
    // Exercises full-live blocks, partial blocks (1, 3, 4, 7, 17, 31 live cols), dead blocks,
    // `-0.0` (0x8) nibbles in all-zero blocks with stale high scales, multi-block w2 overflows
    // crossing 64-col `q` boundaries, and both Interleaved and SplitHalf nibble orders.
    let (d_exp, d_lat) = (512usize, 512usize);
    let (rb1, rs1) = (d_lat / 2, d_lat / 32);
    let (rb2, rs2) = (d_exp / 2, d_exp / 32);

    let pack_nib = |buf: &mut [u8], row: usize, cols: usize, j: usize, nib: u8, order: NibbleOrder| {
        let rb = cols / 2;
        match order {
            NibbleOrder::Interleaved => {
                let b = &mut buf[row * rb + (j >> 1)];
                if (j & 1) == 0 {
                    *b = (*b & 0xF0) | (nib & 0x0F);
                } else {
                    *b = (*b & 0x0F) | ((nib & 0x0F) << 4);
                }
            }
            NibbleOrder::SplitHalf => {
                let b_idx = j / 32;
                let off = j % 32;
                let b = &mut buf[row * rb + b_idx * 16 + (off % 16)];
                if off < 16 {
                    *b = (*b & 0xF0) | (nib & 0x0F);
                } else {
                    *b = (*b & 0x0F) | ((nib & 0x0F) << 4);
                }
            }
        }
    };

    for order in [NibbleOrder::Interleaved, NibbleOrder::SplitHalf] {
        let mut w1_c = vec![0u8; d_exp * rb1];
        let mut w1_s = vec![120u8; d_exp * rs1];
        let mut w2_c = vec![0u8; d_lat * rb2];
        let mut w2_s = vec![120u8; d_lat * rs2];

        // Sparse live pattern per 32-block: [32, 1, 0, 3, 4, 7, 17, 31, 0, 16, ...]
        let counts = [32usize, 1, 0, 3, 4, 7, 17, 31, 0, 16, 2, 32, 0, 5, 0, 9];
        let mut expected_live = Vec::new();
        for (b, &cnt) in counts.iter().enumerate() {
            for off in 0..cnt {
                // Spread odd/even indices inside partial blocks.
                let j = b * 32 + if cnt == 32 { off } else { (off * 3 + 1) % 32 };
                if !expected_live.contains(&(j as u16)) {
                    expected_live.push(j as u16);
                }
            }
        }
        expected_live.sort_unstable();

        // Put `-0.0` (0x8) nibbles in dead rows & zero blocks with stale high scales (140).
        for j in 0..d_exp {
            for k in 0..d_lat {
                pack_nib(&mut w1_c, j, d_lat, k, 0x8, order);
            }
            for b in 0..rs1 {
                w1_s[j * rs1 + b] = 140;
            }
        }
        for n in 0..d_lat {
            for j in 0..d_exp {
                pack_nib(&mut w2_c, n, d_exp, j, 0x8, order);
            }
            for b in 0..rs2 {
                w2_s[n * rs2 + b] = 140;
            }
        }

        // Populate real non-zero weights on expected_live channels.
        for (idx, &j_u16) in expected_live.iter().enumerate() {
            let j = j_u16 as usize;
            for b in 0..rs1 {
                w1_s[j * rs1 + b] = if b == (idx % rs1) {
                    140 // stale scale on an all-(-0.0) block!
                } else {
                    114 + ((j + b) % 10) as u8
                };
                if b == (idx % rs1) {
                    continue;
                }
                for in_b in 0..32 {
                    let k = b * 32 + in_b;
                    let nib = (((j * 3 + k * 5) % 15) + 1) as u8;
                    pack_nib(&mut w1_c, j, d_lat, k, nib, order);
                }
            }
            for n in 0..d_lat {
                let nib = (((n * 7 + j * 11) % 15) + 1) as u8;
                pack_nib(&mut w2_c, n, d_exp, j, nib, order);
            }
        }
        for n in 0..d_lat {
            for b in 0..rs2 {
                // Create several >10-octave w2 overflow blocks including consecutive rows & blocks.
                w2_s[n * rs2 + b] = if (n == 4 || n == 5 || n == 257) && (b == 0 || b == 6 || b == 7) {
                    105
                } else {
                    116 + ((n + b) % 9) as u8
                };
            }
        }

        let scan = scan_mxfp4_live_expert(&w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, order).unwrap();
        assert_eq!(scan.live_j, expected_live, "live_j mismatch for {order:?}");
        let packed = pack_mxfp4_v2_fp8_expert(
            &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
        )
        .unwrap();
        assert_eq!(packed.l_live4, scan.l_live4);
        let packed_ovf: u32 = packed.w2_ovf_by_c128.iter().map(|v| v.len() as u32).sum();
        assert_eq!(packed_ovf, scan.w2_ovf_entries);
        assert!(packed_ovf >= 6, "expected multiple overflow entries, got {packed_ovf}");

        // Independent byte-for-byte check of `w1_codes_fp8` zero-block clearing (`-0.0 -> 0`)
        // and exact reconstruction of every live w1 and w2 weight.
        let (exp_w1, exp_w2) = packed.expand_kn().unwrap();
        let l_pad = packed.l_pad as usize;
        let mut aligned_cols: Vec<Option<usize>> = Vec::new();
        for b in 0..rs2 {
            let cols: Vec<usize> = scan.live_j.iter().map(|&x| x as usize).filter(|&j| j / 32 == b).collect();
            if !cols.is_empty() {
                let aligned = cols.len().div_ceil(4) * 4;
                for &j in &cols {
                    aligned_cols.push(Some(j));
                }
                for _ in cols.len()..aligned {
                    aligned_cols.push(None);
                }
            }
        }
        assert_eq!(aligned_cols.len(), packed.l_live4 as usize);
        for (r_new, col_opt) in aligned_cols.iter().enumerate() {
            let ti = r_new / 256;
            let rl = r_new % 256;
            let r1 = f32::from_bits(u32::from(packed.w1_r1_scale[ti * 256 + rl]) << 16);
            for k in 0..d_lat {
                let got_w1 = crate::fp8::e4m3_to_f32(exp_w1[k * l_pad + r_new]) * r1;
                let r2 = f32::from_bits(u32::from(packed.w2_r2_scale[k]) << 16);
                let res: f32 = packed.w2_ovf_by_c128[k / 128]
                    .iter()
                    .filter(|v| v.local_n == (k % 128) as i32 && v.ti * 4 + v.q == (r_new / 64) as i32)
                    .map(|v| v.w64[r_new % 64])
                    .sum();
                let got_w2 = crate::fp8::e4m3_to_f32(exp_w2[r_new * d_lat + k]) * r2 + res;
                match *col_opt {
                    None => {
                        assert_eq!(got_w1, 0.0, "{order:?} pad row w1 non-zero");
                        assert_eq!(got_w2, 0.0, "{order:?} pad col w2 non-zero");
                    }
                    Some(r_orig) => {
                        let c1 = extract_mxfp4_nibble(&w1_c[r_orig * rb1..(r_orig + 1) * rb1], k, order);
                        let want_w1 = mxfp4_value_f32(c1, w1_s[r_orig * rs1 + k / 32]);
                        assert_eq!(got_w1, want_w1, "{order:?} w1 r_new={r_new} k={k}");
                        // Verify zero-blocks have raw code nibble 0 (not `-0.0` = 8).
                        if packed.w1_dshifts[(ti * rs1 + k / 32) * 256 + rl] == 0xFF {
                            let raw_b = packed.w1_codes_fp8[(ti * rb1 + (k >> 1)) * 256 + 128 * (k & 1) + (rl >> 1)];
                            let raw_n = (raw_b >> (4 * (rl & 1))) & 15;
                            assert_eq!(raw_n, 0, "{order:?} stale -0.0 nibble not cleared");
                        }
                        let c2 = extract_mxfp4_nibble(&w2_c[k * rb2..(k + 1) * rb2], r_orig, order);
                        let want_w2 = mxfp4_value_f32(c2, w2_s[k * rs2 + r_orig / 32]);
                        assert_eq!(got_w2, want_w2, "{order:?} w2 r_new={r_new} k={k}");
                    }
                }
            }
        }
    }
}

/// Independent host reference proof for V2 FP8-143 low UE8M0 scales (`0..=6`), both nibble
/// orders, both `w1` and `w2`, normal-scale invariance (`max_s >= 6`), empty-row `e_base=127`,
/// `d = -5` vs `d = -6` boundary overflow, and scale `255` refusal.
#[test]
fn v2_low_scales_zero_through_six_reconstruct_bit_exact_both_orders() {
    // 1. Exact normal-scale invariance: max_s >= 6 is bit-identical to max_s.saturating_sub(5),
    //    while max_s in 0..=5 pins e_base = 1 (R = 0x0080 = 2^-126, never 0x0000).
    assert_eq!(v2_row_base_exp(false, 0), 127);
    assert_eq!(v2_row_base_exp(false, 254), 127);
    for s in 0..=5u8 {
        assert_eq!(v2_row_base_exp(true, s), 1, "live row max_s={s} must use e_base=1");
    }
    for s in 6..=254u8 {
        assert_eq!(v2_row_base_exp(true, s), s - 5, "normal scale invariance broken at {s}");
    }

    let (d_exp, d_lat) = (256usize, 256usize);
    let (rb1, rs1) = (d_lat / 2, d_lat / 32);
    let (rb2, rs2) = (d_exp / 2, d_exp / 32);

    let pack_nib = |buf: &mut [u8], row: usize, cols: usize, j: usize, nib: u8, order: NibbleOrder| {
        let rb = cols / 2;
        match order {
            NibbleOrder::Interleaved => {
                let b = &mut buf[row * rb + (j >> 1)];
                if (j & 1) == 0 {
                    *b = (*b & 0xF0) | (nib & 0x0F);
                } else {
                    *b = (*b & 0x0F) | ((nib & 0x0F) << 4);
                }
            }
            NibbleOrder::SplitHalf => {
                let b_idx = j / 32;
                let off = j % 32;
                let b = &mut buf[row * rb + b_idx * 16 + (off % 16)];
                if off < 16 {
                    *b = (*b & 0xF0) | (nib & 0x0F);
                } else {
                    *b = (*b & 0x0F) | ((nib & 0x0F) << 4);
                }
            }
        }
    };

    for order in [NibbleOrder::Interleaved, NibbleOrder::SplitHalf] {
        // Case A: live rows spanning max_s in 0..=6 across all 16 E2M1 codes, including:
        //   - single-nonzero w1 row at scale=0 (code=1 -> 0.5 * 2^-127 = 2^-128)
        //   - single-nonzero w2 row at scale=0 (must NOT be misclassified as empty / overflow)
        //   - normal-flagged low scales 2..=5 (code=2 * scale=2 = 2^-125 must NOT become 0!)
        //   - truly empty rows with -0.0 (0x8) nibbles and stale scales 0, 2, 127, 254
        //   - exact boundary d = -5 (max_s=10, min_s=0 -> 0 overflow)
        let mut w1_c = vec![0u8; d_exp * rb1];
        let mut w1_s = vec![2u8; d_exp * rs1];
        let mut w2_c = vec![0u8; d_lat * rb2];
        let mut w2_s = vec![2u8; d_lat * rs2];

        // Live channels: 0..64 (2 full 32-blocks) + 64..96 (3rd 32-block -> crosses q=0/1 at col 64!).
        let live_cols: Vec<usize> = (0..96).collect();

        // Put -0.0 nibbles with stale scales in empty rows of w2 (rows 20..24) to verify
        // empty-row detection ignores -0.0 and retains e_base=127 (using <=252 so finite scan
        // keeps exact live_cols; scale 254 is tested directly via v2_row_base_exp above).
        let stale_scales = [0u8, 2, 127, 252];
        for (i, &st) in stale_scales.iter().enumerate() {
            let n = 20 + i;
            for j in 0..d_exp {
                pack_nib(&mut w2_c, n, d_exp, j, 0x8, order);
            }
            for b in 0..rs2 {
                w2_s[n * rs2 + b] = st;
            }
        }

        // Populate live w1 rows:
        //   j=0..=6: all 16 codes with max_s = j as u8 (block 0..=j has scales 0..=j)
        //   j=7: single nonzero (code=1, scale=0) with remaining blocks all -0.0 and stale scale 127
        //   j=8: exact boundary d=-5 (block 0 scale=0, block 1 scale=10 -> e_base=5, 0 err!)
        //   j=9..96: normal-flagged low scale=2, code=2 (1.0 * 2^-125 = 2^-125)
        for &j in &live_cols {
            match j {
                0..=6 => {
                    let max_s = j as u8;
                    for b in 0..rs1 {
                        w1_s[j * rs1 + b] = (b as u8).min(max_s);
                    }
                    for k in 0..d_lat {
                        let code = (k & 15) as u8;
                        pack_nib(&mut w1_c, j, d_lat, k, code, order);
                    }
                }
                7 => {
                    for b in 0..rs1 {
                        w1_s[j * rs1 + b] = if b == 0 { 0 } else { 127 };
                    }
                    for k in 0..d_lat {
                        pack_nib(&mut w1_c, j, d_lat, k, 0x8, order);
                    }
                    pack_nib(&mut w1_c, j, d_lat, 3, 1, order); // 0.5 * 2^-127 = 2^-128
                }
                8 => {
                    for b in 0..rs1 {
                        w1_s[j * rs1 + b] = if b == 0 { 0 } else { 10 };
                    }
                    pack_nib(&mut w1_c, j, d_lat, 0, 5, order); // -? +3.0 * 2^-127
                    pack_nib(&mut w1_c, j, d_lat, 32, 2, order); // 1.0 * 2^-117
                }
                _ => {
                    for b in 0..rs1 {
                        w1_s[j * rs1 + b] = 2;
                    }
                    pack_nib(&mut w1_c, j, d_lat, 0, 2, order); // 1.0 * 2^-125
                }
            }
        }

        // Populate live w2 rows:
        //   n=0..=6: all 16 codes across live_cols with max_s = n as u8
        //   n=7: single nonzero at (n=7, j=0) with code=1, scale=0; all other blocks -0.0 stale 127
        //   n=8: exact boundary d=-5 (block 0 scale=0, block 1 scale=10 -> 0 overflow)
        //   n=9: normal-flagged scale=2, code=2 on every live col -> 2^-125
        for n in 0..=6 {
            let max_s = n as u8;
            for b in 0..rs2 {
                w2_s[n * rs2 + b] = (b as u8).min(max_s);
            }
            for &j in &live_cols {
                pack_nib(&mut w2_c, n, d_exp, j, (j & 15) as u8, order);
            }
        }
        for b in 0..rs2 {
            w2_s[7 * rs2 + b] = if b == 0 { 0 } else { 127 };
        }
        for j in 0..d_exp {
            pack_nib(&mut w2_c, 7, d_exp, j, 0x8, order);
        }
        pack_nib(&mut w2_c, 7, d_exp, 0, 1, order); // single nonzero at scale=0!

        for b in 0..rs2 {
            w2_s[8 * rs2 + b] = if b == 0 { 0 } else { 10 };
        }
        pack_nib(&mut w2_c, 8, d_exp, 0, 7, order); // 6.0 * 2^-127
        pack_nib(&mut w2_c, 8, d_exp, 32, 3, order); // 1.5 * 2^-117

        for b in 0..rs2 {
            w2_s[9 * rs2 + b] = 2;
        }
        for &j in &live_cols {
            pack_nib(&mut w2_c, 9, d_exp, j, 2, order); // code=2 * scale=2 = 2^-125
        }

        let scan = scan_mxfp4_live_expert(&w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, order).unwrap();
        assert_eq!(scan.live_j.len(), live_cols.len(), "{order:?} live_j len");
        assert_eq!(scan.w2_ovf_entries, 0, "{order:?} Case A must have 0 scan overflow");

        let packed = pack_mxfp4_v2_fp8_expert(
            &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
        )
        .unwrap();
        assert_eq!(packed.w2_ovf_blks, 0, "{order:?} Case A must have 0 packed overflow blocks");
        let packed_ovf: u32 = packed.w2_ovf_by_c128.iter().map(|v| v.len() as u32).sum();
        assert_eq!(packed_ovf, 0, "{order:?} Case A must have 0 packed overflow entries");

        // Check R1 and R2 BF16 scales directly:
        for r in 0..=7usize {
            assert_eq!(packed.w1_r1_scale[r], 0x0080, "{order:?} w1 row {r} R1 must be 2^-126");
            assert_eq!(packed.w2_r2_scale[r], 0x0080, "{order:?} w2 row {r} R2 must be 2^-126");
        }
        assert_eq!(packed.w1_r1_scale[8], 5u16 << 7, "{order:?} w1 d=-5 boundary R1");
        assert_eq!(packed.w2_r2_scale[8], 5u16 << 7, "{order:?} w2 d=-5 boundary R2");
        assert_eq!(packed.w1_r1_scale[9], 0x0080, "{order:?} w1 scale=2 R1 must be 2^-126");
        assert_eq!(packed.w2_r2_scale[9], 0x0080, "{order:?} w2 scale=2 R2 must be 2^-126");
        for n in 20..24 {
            assert_eq!(packed.w2_r2_scale[n], 0x3F80, "{order:?} empty w2 row {n} must keep R2=1.0");
        }

        // Bit-exact reconstruction of every live w1 and w2 weight via expand_kn()!
        let (exp_w1, exp_w2) = packed.expand_kn().unwrap();
        let l_pad = packed.l_pad as usize;
        for (r_new, &j_u16) in scan.live_j.iter().enumerate() {
            let r_orig = j_u16 as usize;
            let r1 = f32::from_bits(u32::from(packed.w1_r1_scale[r_new]) << 16);
            for k in 0..d_lat {
                let got_w1 = crate::fp8::e4m3_to_f32(exp_w1[k * l_pad + r_new]) * r1;
                let c1 = extract_mxfp4_nibble(&w1_c[r_orig * rb1..(r_orig + 1) * rb1], k, order);
                let want_w1 = mxfp4_value_f32(c1, w1_s[r_orig * rs1 + k / 32]);
                // Normalize -0.0 to +0.0 since V2 maps both zero codes to +0.0.
                let want_w1_nz = if want_w1 == 0.0 { 0.0f32 } else { want_w1 };
                assert_eq!(
                    got_w1.to_bits(),
                    want_w1_nz.to_bits(),
                    "{order:?} w1 r={r_orig} k={k}: got {got_w1:e} want {want_w1_nz:e}"
                );

                let r2 = f32::from_bits(u32::from(packed.w2_r2_scale[k]) << 16);
                let got_w2 = crate::fp8::e4m3_to_f32(exp_w2[r_new * d_lat + k]) * r2;
                let c2 = extract_mxfp4_nibble(&w2_c[k * rb2..(k + 1) * rb2], r_orig, order);
                let want_w2 = mxfp4_value_f32(c2, w2_s[k * rs2 + r_orig / 32]);
                let want_w2_nz = if want_w2 == 0.0 { 0.0f32 } else { want_w2 };
                assert_eq!(
                    got_w2.to_bits(),
                    want_w2_nz.to_bits(),
                    "{order:?} w2 n={k} j={r_orig}: got {got_w2:e} want {want_w2_nz:e}"
                );
            }
        }
        // Spot-check the exact headline values explicitly:
        let r2_n9 = f32::from_bits(u32::from(packed.w2_r2_scale[9]) << 16);
        assert_eq!(
            (crate::fp8::e4m3_to_f32(exp_w2[9]) * r2_n9).to_bits(),
            2f32.powi(-125).to_bits(),
            "{order:?} code=2 * scale=2 must equal 2^-125"
        );
        let r2_n7 = f32::from_bits(u32::from(packed.w2_r2_scale[7]) << 16);
        // Exact IEEE-754 f32 subnormal 2^-128 = 0x0020_0000 (note: 2f32.powi(-128) overflows 2^128 to +Inf -> 0).
        assert_eq!(
            (crate::fp8::e4m3_to_f32(exp_w2[7]) * r2_n7).to_bits(),
            0x0020_0000u32,
            "{order:?} single-nonzero scale=0 must equal 2^-128 (0x0020_0000)"
        );

        // Case B: normal-flagged low-scale expert where ALL scales are in 2..=5 (so
        // w1_scales_normal && w2_scales_normal are TRUE even though old max_s.saturating_sub(5)
        // produced R = 0x0000!).
        let w1_s_norm2 = vec![2u8; d_exp * rs1];
        let w2_s_norm2 = vec![2u8; d_lat * rs2];
        let norm_scan = scan_mxfp4_live_expert(
            &w1_c, &w1_s_norm2, &w2_c, &w2_s_norm2, d_exp, d_lat, order,
        )
        .unwrap();
        assert!(norm_scan.w1_scales_normal && norm_scan.w2_scales_normal);
        assert_eq!(norm_scan.w2_ovf_entries, 0);
        let norm_packed = pack_mxfp4_v2_fp8_expert(
            &w1_c, &w1_s_norm2, &w2_c, &w2_s_norm2, d_exp, d_lat, &norm_scan.live_j, order,
        )
        .unwrap();
        assert_eq!(norm_packed.w2_r2_scale[9], 0x0080);
        let (_, norm_w2) = norm_packed.expand_kn().unwrap();
        assert_eq!(
            (crate::fp8::e4m3_to_f32(norm_w2[9]) * f32::from_bits(0x0080u32 << 16)).to_bits(),
            2f32.powi(-125).to_bits(),
            "{order:?} normal-flagged scale=2 lost weight!"
        );

        // Case C: exact overflow boundary d = -6 (max_s=11, min_s=0) crossing a 64-col q boundary:
        //   - w2 row 10 has block 1 (cols 32..64, q=0) and block 2 (cols 64..96, q=1) at scale=0,
        //     and block 0 (cols 0..32) at scale=11 -> e_base=6, d=-6 on blocks 1 & 2 -> 2 exact
        //     overflow entries (ti=0,q=0 and ti=0,q=1).
        w2_s[10 * rs2] = 11;
        w2_s[10 * rs2 + 1] = 0;
        w2_s[10 * rs2 + 2] = 0;
        pack_nib(&mut w2_c, 10, d_exp, 0, 2, order); // 1.0 * 2^-116
        pack_nib(&mut w2_c, 10, d_exp, 63, 4, order); // 2.0 * 2^-127 (q=0, last lane 63)
        pack_nib(&mut w2_c, 10, d_exp, 64, 6, order); // 4.0 * 2^-127 (q=1, first lane 0)
        let (scan_l4, scan_ovf) = compute_v2_l_live4_and_ovf_count(
            &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
        );
        assert_eq!(scan_ovf, 2, "{order:?} d=-6 crossing q=0/1 must produce 2 overflow entries");
        let ovf_packed = pack_mxfp4_v2_fp8_expert(
            &w1_c, &w1_s, &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
        )
        .unwrap();
        assert_eq!(ovf_packed.l_live4, scan_l4);
        let ovf_entries: u32 = ovf_packed.w2_ovf_by_c128.iter().map(|v| v.len() as u32).sum();
        assert_eq!(ovf_entries, scan_ovf);
        assert_eq!(ovf_packed.w2_r2_scale[10], 6u16 << 7);
        let (_, ovf_w2) = ovf_packed.expand_kn().unwrap();
        let r2_10 = f32::from_bits(u32::from(ovf_packed.w2_r2_scale[10]) << 16);
        for &j in &[0usize, 63, 64] {
            let res: f32 = ovf_packed.w2_ovf_by_c128[0]
                .iter()
                .filter(|v| v.local_n == 10 && v.ti == 0 && v.q == (j / 64) as i32)
                .map(|v| v.w64[j % 64])
                .sum();
            let got = crate::fp8::e4m3_to_f32(ovf_w2[j * d_lat + 10]) * r2_10 + res;
            let c2 = extract_mxfp4_nibble(&w2_c[10 * rb2..11 * rb2], j, order);
            let want = mxfp4_value_f32(c2, w2_s[10 * rs2 + j / 32]);
            assert_eq!(got.to_bits(), want.to_bits(), "{order:?} d=-6 ovf j={j}");
        }

        // Case D: w1 d = -6 (max_s=11, min_s=0) must be refused cleanly, and scale 255 refused.
        let mut w1_s_bad = w1_s.clone();
        w1_s_bad[8 * rs1 + 1] = 11; // block 0 is scale=0, block 1 is scale=11 -> d=-6
        assert!(
            pack_mxfp4_v2_fp8_expert(
                &w1_c, &w1_s_bad, &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
            )
            .is_err(),
            "{order:?} w1 d=-6 must be refused"
        );
        w1_s_bad[0] = 255;
        assert!(
            pack_mxfp4_v2_fp8_expert(
                &w1_c, &w1_s_bad, &w2_c, &w2_s, d_exp, d_lat, &scan.live_j, order,
            )
            .is_err(),
            "{order:?} scale 255 must be refused"
        );
    }
}

/// One dot of `v2_comb_2row_gaudi2.c`: 64 products and the sum of its six shuffles.
fn kernel_dot(act: &[f32], w: &[f32]) -> f32 {
    let mut v: Vec<f32> = act.iter().zip(w).map(|(a, w)| a * w).collect();
    for bit in [8usize, 4, 2, 1, 16, 32] {
        v = (0..64).map(|i| v[i] + v[i ^ bit]).collect();
    }
    v[0]
}

/// What the kernel leaves in the 128 outputs, reading the tables as it does.
fn kernel_corrections(meta: &[i32], w: &[f32], act: &[f32], y: &mut [f32; 128]) {
    let window = |p: usize| (4 * meta[4 * p + 1] + meta[4 * p + 2]) as usize * 64;
    let (mut p, mut end) = (0, meta.len() / 4);
    if meta[0] < 0 {
        let a = act[window(0) + !meta[0] as usize];
        for (y, &w) in y.iter_mut().zip(&w[..128]) {
            if w != 0.0 {
                *y += a * w + 0.0;
            }
        }
        (p, end) = (2, meta[3] as usize);
    }
    for p in p..end {
        y[meta[4 * p] as usize] += kernel_dot(&act[window(p)..window(p) + 64], &w[64 * p..64 * p + 64]);
    }
}

fn correction(local_n: i32, window: i32, weights: &[(usize, f32)]) -> V2W2OvfEntry {
    let mut w64 = [0.0; 64];
    for &(lane, w) in weights {
        w64[lane] = w;
    }
    V2W2OvfEntry { local_n, ti: window / 4, q: window % 4, w64 }
}

#[test]
fn grouped_w2_corrections_keep_every_bit_and_the_planned_records() {
    let mut seed = 0x1667u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize
    };
    let mut pairs = 0;
    for case in 0..400 {
        let windows = 8;
        let mut entries = Vec::new();
        let hot = (next() % windows, next() % 64);
        for n in 0..128 {
            for _ in 0..next() % 4 {
                let weight = |x: usize| (1 + x % 6) as f32 * 2f32.powi(-9 - (x / 7 % 12) as i32) * if x & 64 == 0 { 1.0 } else { -1.0 };
                let (window, lane) = if next() % 4 > 0 { hot } else { (next() % windows, next() % 64) };
                let mut at = vec![(lane, weight(next()))];
                if next() % 5 == 0 {
                    at.push((next() % 64, weight(next())));
                }
                entries.push(correction(n, window as i32, &at));
            }
        }
        if case % 4 == 0 {
            entries.truncate(next() % 40);
        }
        let (mut meta, mut w, mut raw_meta, mut raw_w) = (vec![], vec![], vec![], vec![]);
        let rows = append_w2_corrections(&entries, windows as u32 / 4, entries.len() as u32, &mut meta, &mut w);
        let idx = [0, entries.len() as i32];
        check_w2_corrections(&idx, &meta, &w, windows as u32 / 4).unwrap();
        // One tile less, and some entry reads outside the row.
        let far = entries.iter().any(|e| e.ti == 1);
        assert_eq!(check_w2_corrections(&idx, &meta, &w, 1).is_err(), far);
        for e in &entries {
            raw_meta.extend_from_slice(&[e.local_n, e.ti, e.q, 0]);
            raw_w.extend_from_slice(&e.w64);
        }
        assert_eq!((meta.len(), w.len()), (raw_meta.len(), raw_w.len()));
        if rows == 0 {
            assert_eq!((&meta, &w), (&raw_meta, &raw_w));
        } else {
            pairs += 1;
            assert!(rows >= 16 && (-64..0).contains(&meta[0]));
            assert_eq!(meta[3] as usize, 2 + entries.len() - rows);
            assert_eq!(w[..128].iter().filter(|w| **w != 0.0).count(), rows);
            // What nobody reads is zero.
            assert!(meta[4 * meta[3] as usize..].iter().all(|&m| m == 0));
            assert!(w[64 * meta[3] as usize..].iter().all(|w| w.to_bits() == 0));
        }
        if entries.is_empty() {
            continue;
        }
        for zero in [false, true] {
            // Activations are squares: zeros and positive numbers.
            let act: Vec<f32> = (0..windows * 64)
                .map(|j| if next() % 3 == 0 || (zero && j == hot.0 * 64 + hot.1) { 0.0 } else { (1 + next() % 255) as f32 * 2f32.powi(-7) })
                .collect();
            let start: [f32; 128] = std::array::from_fn(|n| if n % 5 == 0 { -0.0 } else { (next() as f32 - 8e6) * 2f32.powi(-24) });
            let (mut a, mut b) = (start, start);
            kernel_corrections(&raw_meta, &raw_w, &act, &mut a);
            kernel_corrections(&meta, &w, &act, &mut b);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "case {case}");
        }
    }
    assert!(pairs > 200, "{pairs}");
}

#[test]
fn w2_corrections_are_grouped_only_where_every_rule_holds() {
    let rows = |entries: &[V2W2OvfEntry]| {
        let (mut meta, mut w) = (vec![], vec![]);
        let n = append_w2_corrections(entries, 3, entries.len() as u32, &mut meta, &mut w);
        assert_eq!(meta.len(), 4 * entries.len());
        (n, meta)
    };
    let plain = |n: i32| (0..n).map(|i| correction(i, 9, &[(3, -0.5)])).collect::<Vec<_>>();
    assert_eq!(rows(&plain(V2_W2_PAIR_MIN_ROWS as i32 - 1)).0, 0);
    let (n, meta) = rows(&plain(16));
    assert_eq!((n, &meta[..8]), (16, &[!3, 2, 1, 2, !3, 2, 1, 0][..]));

    // A later entry of an output stays behind the pair, also when it reads the same activation.
    let mut twice = plain(16);
    twice.insert(1, correction(0, 9, &[(3, 2.0)]));
    let (n, meta) = rows(&twice);
    assert_eq!((n, meta[3], &meta[8..12]), (16, 3, &[0, 2, 1, 0][..]));

    // An output whose first entry is another one keeps both, in order.
    let mut later = plain(17);
    later.insert(5, correction(5, 2, &[(3, 1.0)]));
    let (n, meta) = rows(&later);
    assert_eq!((n, meta[3], meta[8..16].to_vec()), (16, 4, vec![5, 0, 2, 0, 5, 2, 1, 0]));

    // Each of these entries is no single normal weight, so 16 outputs become 15.
    for bad in [&[(3, -0.5), (4, 1.0)][..], &[(3, -0.5), (4, -0.0)], &[(3, f32::MIN_POSITIVE / 2.0)], &[(3, f32::NAN)], &[(3, f32::INFINITY)], &[]] {
        let mut e = plain(16);
        e[7] = correction(7, 9, bad);
        assert_eq!(rows(&e).0, 0, "{bad:?}");
    }
    for (local_n, q) in [(-1, 1), (128, 1), (7, 4), (7, -1)] {
        let mut e = plain(16);
        (e[7].local_n, e[7].q) = (local_n, q);
        assert_eq!(rows(&e).0, 0, "{local_n} {q}");
    }
    // Nano: 128 outputs of one window with several weights each, at most 13 of them with one.
    let nano: Vec<_> = (0..128).map(|n| if n < 13 { correction(n, 9, &[(3, 1.0)]) } else { correction(n, 9, &[(3, 1.0), (5, 2.0)]) }).collect();
    assert_eq!(rows(&nano).0, 0);
}

#[test]
fn w2_correction_tables_the_kernel_cannot_read_are_refused() {
    let entries: Vec<_> = (0..20).map(|n| correction(n, 9, &[(3, -0.5)])).collect();
    let pack = |records: u32| {
        let (mut meta, mut w) = (vec![7, 1, 2, 0], vec![0.5; 64]);
        let rows = append_w2_corrections(&entries[..18], 3, records, &mut meta, &mut w);
        (rows, meta, w)
    };
    // A table planned too short for the group keeps the single entries.
    assert_eq!(pack(18).0, 0);
    let (rows, meta, w) = pack(19);
    assert_eq!((rows, meta.len()), (18, 4 * 19));
    let idx = [0, 1, 0, 0, 1, 18];
    let check = |idx: &[i32], meta: &[i32], w: &[f32], tiles| check_w2_corrections(idx, meta, w, tiles);
    check(&idx, &meta, &w, 3).unwrap();
    check(&[], &meta, &w, 3).unwrap();
    check(&idx, &meta, &w, 2).unwrap_err();
    for range in [[2, 18], [-1, 18], [1, -18], [1, 19], [19, 1], [0, i32::MAX], [i32::MAX, 1]] {
        check(&range, &meta, &w, 3).unwrap_err();
    }
    // A second group cannot reuse a pair or a record of its unread padding.
    for offset in [1, 4, 18] {
        check(&[1, 18, offset, 1], &meta, &w, 3).unwrap_err();
    }
    for (at, value) in [(8, !2), (9, 1), (10, 0), (11, 1), (7, 3)] {
        let mut broken = meta.clone();
        broken[at] = value;
        check(&idx, &broken, &w, 3).expect_err(&format!("paired word {at} = {value}"));
    }
    for value in [0.0, -0.0, f32::MIN_POSITIVE / 2.0, f32::INFINITY, f32::NAN] {
        let mut broken = w.clone();
        broken[64] = value;
        check(&idx, &meta, &broken, 3).expect_err(&format!("paired weight {value:?}"));
    }
    // Only the two active records are part of this pair.
    let mut padding = w.clone();
    padding[3 * 64..].fill(f32::NAN);
    check(&idx, &meta, &padding, 3).unwrap();
    check(&idx, &meta, &w[..64 * 18], 3).unwrap_err();
    check(&idx, &meta[..4 * 19 - 1], &w, 3).unwrap_err();
    check(&idx[..5], &meta, &w, 3).unwrap_err();
    // Words of the pair at record 1: tag, tile, quarter, length, and the tile of its second record.
    for (word, value) in [(0, -65), (0, 128), (0, i32::MIN), (1, 3), (1, -1), (2, 4), (2, -1), (3, 1), (3, 19), (3, -2), (5, 3)] {
        let mut broken = meta.clone();
        broken[4 + word] = value;
        check(&idx, &broken, &w, 3).expect_err(&format!("word {word} = {value}"));
    }
    // A single entry, and one behind a pair.
    for (at, value) in [(0, 128), (0, -1), (1, 3), (2, 4)] {
        let mut broken = meta.clone();
        broken[at] = value;
        check(&idx, &broken, &w, 3).expect_err(&format!("word {at} = {value}"));
    }
    let mut behind = entries.clone();
    behind.push(correction(127, 11, &[(63, 1.0), (0, 1.0)]));
    let (mut meta, mut w) = (vec![], vec![]);
    assert_eq!(append_w2_corrections(&behind, 3, 21, &mut meta, &mut w), 20);
    assert_eq!(meta[8..12], [127, 2, 3, 0]);
    check(&[0, 21], &meta, &w, 3).unwrap();
    meta[8] = 128;
    check(&[0, 21], &meta, &w, 3).unwrap_err();
}
