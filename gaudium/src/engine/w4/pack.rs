//! Packs 4-bit experts from safetensors or GGUF files into the tiles the card reads.

use super::{mxfp4_value_bf16_bits, NibbleOrder, W4Format, W4TiledExtents};
use crate::safetensors::SafetensorsStore;

mod tile;
pub use tile::{mxfp4_tiled_code_pos, mxfp4_tiled_scale_pos, pack_mxfp4_tile_scales};

/// Packs one 256-row tile of row-major MXFP4 codes (`[256, rb]`, `rb = in_cols / 2`) into its
/// contiguous tiled HBM slice (`[256, rb]` = `rb` column strips of 128 low-col bytes followed by
/// 128 high-col bytes). Overwrites every byte of `dst_tile` without requiring pre-zeroing.
///
/// On `x86_64`, `NibbleOrder::Interleaved` processes 64-byte (one full cache line) column strips
/// into a 16 KiB L1-hot write-back stack buffer via SSE2 16x16 in-register transposes, then issues
/// one single 16 KiB sequential burst to `dst_tile`. Keeping all strided stores in L1 stack RAM
/// and streaming strictly sequential bursts to `dst_tile` avoids write-combining / pinned DMA
/// buffer thrashing when packing directly into session `UploadBuffer`s.
// TODO(rusty-bends-overhaul): prove bit-for-bit equivalence to per-nibble `mxfp4_tiled_code_pos`
// for all `rb > 0` and exact coverage of `dst_tile[0..256 * rb]`.
pub fn pack_mxfp4_tile_codes(
    src_tile: &[u8],
    rb: usize,
    order: NibbleOrder,
    dst_tile: &mut [u8],
) -> Result<(), String> {
    match order {
        NibbleOrder::Interleaved => tile::pack_mxfp4_tile_codes_interleaved(src_tile, rb, dst_tile),
        NibbleOrder::SplitHalf => tile::pack_mxfp4_tile_codes_split_half(src_tile, rb, dst_tile),
    }
}

/// Packs one expert's row-major MXFP4 matrix (`codes: [out_rows, in_cols / 2]`, `scales:
/// [out_rows, in_cols / 32]`) into its tiled HBM destination slices (`dst_codes:
/// [256, in_cols / 2, tiles]`, `dst_scales: [256, in_cols / 32, tiles]`).
pub fn pack_mxfp4_expert_into(
    src_codes: &[u8],
    src_scales: &[u8],
    out_rows: usize,
    in_cols: usize,
    order: NibbleOrder,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<(), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1)?;
    let (rb, rs) = (ext.inner_cols as usize, ext.nblk as usize);
    if src_codes.len() != out_rows * rb || src_scales.len() != out_rows * rs {
        return Err(format!(
            "MXFP4 expert source mismatch: codes={} (need {}), scales={} (need {})",
            src_codes.len(),
            out_rows * rb,
            src_scales.len(),
            out_rows * rs
        ));
    }
    if dst_codes.len() != ext.code_bytes as usize || dst_scales.len() != ext.scale_bytes as usize {
        return Err(format!(
            "MXFP4 expert dst mismatch: codes={} (need {}), scales={} (need {})",
            dst_codes.len(),
            ext.code_bytes,
            dst_scales.len(),
            ext.scale_bytes
        ));
    }
    let tiles = ext.tiles as usize;
    let tc = 256 * rb;
    let ts = 256 * rs;
    for tt in 0..tiles {
        pack_mxfp4_tile_codes(
            &src_codes[tt * tc..(tt + 1) * tc],
            rb,
            order,
            &mut dst_codes[tt * tc..(tt + 1) * tc],
        )?;
        pack_mxfp4_tile_scales(
            &src_scales[tt * ts..(tt + 1) * ts],
            rs,
            &mut dst_scales[tt * ts..(tt + 1) * ts],
        )?;
    }
    Ok(())
}

/// Packs one expert stored as GGUF `MXFP4` blocks (17 bytes per 32 weights: 1 UE8M0 scale byte +
/// 16 split-half code bytes) into the shared tiled HBM layout.
pub fn pack_mxfp4_gguf_expert_into(
    gguf_blocks: &[u8],
    out_rows: usize,
    in_cols: usize,
    dst_codes: &mut [u8],
    dst_scales: &mut [u8],
) -> Result<(), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1)?;
    let rs = ext.nblk as usize;
    let row_block_bytes = rs * 17;
    if gguf_blocks.len() != out_rows * row_block_bytes {
        return Err(format!(
            "GGUF MXFP4 source length {} != expected {} for [{out_rows}, {in_cols}]",
            gguf_blocks.len(),
            out_rows * row_block_bytes
        ));
    }
    let mut flat_codes = vec![0u8; out_rows * ext.inner_cols as usize];
    let mut flat_scales = vec![0u8; out_rows * rs];
    for r in 0..out_rows {
        let row_src = &gguf_blocks[r * row_block_bytes..(r + 1) * row_block_bytes];
        let row_c = &mut flat_codes[r * ext.inner_cols as usize..(r + 1) * ext.inner_cols as usize];
        let row_s = &mut flat_scales[r * rs..(r + 1) * rs];
        for b in 0..rs {
            let blk = &row_src[b * 17..(b + 1) * 17];
            row_s[b] = blk[0];
            row_c[b * 16..(b + 1) * 16].copy_from_slice(&blk[1..17]);
        }
    }
    pack_mxfp4_expert_into(
        &flat_codes,
        &flat_scales,
        out_rows,
        in_cols,
        NibbleOrder::SplitHalf,
        dst_codes,
        dst_scales,
    )
}

/// Loads and packs `experts` per-expert MXFP4 safetensors from `store` into the shared tiled HBM
/// pools `[256, in_cols / 2, tiles, experts]` (`U8`) and `[256, in_cols / 32, tiles, experts]`
/// (`U8`).
///
/// `name_fn(e)` returns `(code_tensor_name, scale_tensor_name)` for expert `e`, e.g.
/// `("layers.5.experts.0.w1.weight", "layers.5.experts.0.w1.weight_scale")`.
/// Validates dtype (`U8` for both), exact `[out_rows, in_cols / 2]` and `[out_rows, in_cols / 32]`
/// shapes, and exact mapped byte lengths fail-closed before reading any bytes.
pub fn pack_mxfp4_safetensors_experts<F>(
    store: &SafetensorsStore,
    experts: usize,
    out_rows: usize,
    in_cols: usize,
    name_fn: F,
) -> Result<(Vec<u8>, Vec<u8>, W4TiledExtents), String>
where
    F: Fn(usize) -> (String, String),
{
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, experts as u64)?;
    let rb = ext.inner_cols;
    let rs = ext.nblk;
    let mut slices: Vec<(&[u8], &[u8])> = Vec::with_capacity(experts);
    for e in 0..experts {
        let (c_name, s_name) = name_fn(e);
        let c_meta = store
            .get(&c_name)
            .map_err(|err| format!("missing MXFP4 codes tensor '{c_name}': {err}"))?;
        let s_meta = store
            .get(&s_name)
            .map_err(|err| format!("missing MXFP4 scale tensor '{s_name}': {err}"))?;
        if c_meta.dtype != "U8" || c_meta.shape != [out_rows as u64, rb] {
            return Err(format!(
                "MXFP4 codes tensor '{c_name}' is {} {:?}, expected U8 [{out_rows}, {rb}]",
                c_meta.dtype, c_meta.shape
            ));
        }
        if s_meta.dtype != "U8" || s_meta.shape != [out_rows as u64, rs] {
            return Err(format!(
                "MXFP4 scale tensor '{s_name}' is {} {:?}, expected U8 [{out_rows}, {rs}]",
                s_meta.dtype, s_meta.shape
            ));
        }
        let c_bytes = store
            .tensor_bytes(&c_name)
            .map_err(|err| format!("read '{c_name}': {err}"))?
            .ok_or_else(|| format!("MXFP4 codes tensor '{c_name}' is not mapped"))?;
        let s_bytes = store
            .tensor_bytes(&s_name)
            .map_err(|err| format!("read '{s_name}': {err}"))?
            .ok_or_else(|| format!("MXFP4 scale tensor '{s_name}' is not mapped"))?;
        let want_c = out_rows * rb as usize;
        let want_s = out_rows * rs as usize;
        if c_bytes.len() != want_c || s_bytes.len() != want_s {
            return Err(format!(
                "MXFP4 expert {e} byte size mismatch: codes={} (need {want_c}), scales={} (need {want_s})",
                c_bytes.len(),
                s_bytes.len()
            ));
        }
        slices.push((c_bytes, s_bytes));
    }

    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    let mut codes = vec![0u8; ext.code_bytes as usize];
    let mut scales = vec![0u8; ext.scale_bytes as usize];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 32);
    let per = experts.div_ceil(threads).max(1);
    crate::threads::scope_result(|sc| {
        let mut handles = Vec::new();
        for (chunk_idx, (c_chunk, s_chunk)) in codes
            .chunks_mut(per * exp_c)
            .zip(scales.chunks_mut(per * exp_s))
            .enumerate()
        {
            let e0 = chunk_idx * per;
            let cnt = c_chunk.len() / exp_c;
            let src = &slices[e0..e0 + cnt];
            handles.push(sc.spawn(move || -> Result<(), String> {
                for (le, &(sc_bytes, ss_bytes)) in src.iter().enumerate() {
                    pack_mxfp4_expert_into(
                        sc_bytes,
                        ss_bytes,
                        out_rows,
                        in_cols,
                        NibbleOrder::Interleaved,
                        &mut c_chunk[le * exp_c..(le + 1) * exp_c],
                        &mut s_chunk[le * exp_s..(le + 1) * exp_s],
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            crate::threads::wait(h)
                .map_err(|_| "MXFP4 safetensors packer thread panicked".to_string())??;
        }
        Ok::<(), String>(())
    })?;
    Ok((codes, scales, ext))
}

/// Loads and packs a single stacked `[experts, out_rows, in_cols / 2]` + `[experts, out_rows,
/// in_cols / 32]` MXFP4 pair from raw slices into the shared tiled HBM layout.
pub fn pack_mxfp4_stacked(
    src_codes: &[u8],
    src_scales: &[u8],
    experts: usize,
    out_rows: usize,
    in_cols: usize,
    order: NibbleOrder,
) -> Result<(Vec<u8>, Vec<u8>, W4TiledExtents), String> {
    let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, experts as u64)?;
    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    if src_codes.len() != ext.code_bytes as usize || src_scales.len() != ext.scale_bytes as usize {
        return Err(format!(
            "stacked MXFP4 length mismatch: codes={} (need {}), scales={} (need {})",
            src_codes.len(),
            ext.code_bytes,
            src_scales.len(),
            ext.scale_bytes
        ));
    }
    let mut dst_codes = vec![0u8; ext.code_bytes as usize];
    let mut dst_scales = vec![0u8; ext.scale_bytes as usize];
    for e in 0..experts {
        pack_mxfp4_expert_into(
            &src_codes[e * exp_c..(e + 1) * exp_c],
            &src_scales[e * exp_s..(e + 1) * exp_s],
            out_rows,
            in_cols,
            order,
            &mut dst_codes[e * exp_c..(e + 1) * exp_c],
            &mut dst_scales[e * exp_s..(e + 1) * exp_s],
        )?;
    }
    Ok((dst_codes, dst_scales, ext))
}

/// Host reference matching `kernels/tpc/mxfp4_deq_gaudi2.c`: unpacks one expert `e` from the
/// tiled MXFP4 pools (`[256, K/2, tiles, E]`, `[256, K/32, tiles, E]`) into dense `BLayout::Kn`
/// BF16 `[N, K]` (column-0-fastest: `out[col * N + row]`).
pub fn unpack_tiled_mxfp4_to_kn_bf16(
    codes: &[u8],
    scales: &[u8],
    ext: W4TiledExtents,
    expert: usize,
) -> Result<Vec<u16>, String> {
    if ext.format != W4Format::MXFP4 {
        return Err("unpack_tiled_mxfp4_to_kn_bf16 requires W4Format::MXFP4".into());
    }
    if expert >= ext.experts as usize {
        return Err(format!("expert {expert} out of range {}", ext.experts));
    }
    if codes.len() != ext.code_bytes as usize || scales.len() != ext.scale_bytes as usize {
        return Err("tiled MXFP4 buffer size mismatch".into());
    }
    let exp_c = ext.expert_code_bytes() as usize;
    let exp_s = ext.expert_scale_bytes() as usize;
    let c_e = &codes[expert * exp_c..(expert + 1) * exp_c];
    let s_e = &scales[expert * exp_s..(expert + 1) * exp_s];
    let n = ext.out_rows() as usize;
    let k = ext.in_cols as usize;
    let nblk = ext.nblk as usize;
    let tiles = ext.tiles as usize;
    let mut out = vec![0u16; k * n];
    for tt in 0..tiles {
        for blk in 0..nblk {
            let s_off = mxfp4_tiled_scale_pos(nblk, tt, blk, 0);
            let s_vec = &s_e[s_off..s_off + 256];
            for c in 0..32 {
                let col = blk * 32 + c;
                let (c_off, _) = mxfp4_tiled_code_pos(k, tt, col, 0);
                let c_half = &c_e[c_off..c_off + 128];
                let dst = &mut out[col * n + tt * 256..col * n + (tt + 1) * 256];
                for pair in 0..128 {
                    let byte = c_half[pair];
                    let r0 = 2 * pair;
                    let r1 = r0 + 1;
                    dst[r0] = mxfp4_value_bf16_bits(byte & 0x0F, s_vec[r0]);
                    dst[r1] = mxfp4_value_bf16_bits(byte >> 4, s_vec[r1]);
                }
            }
        }
    }
    Ok(out)
}
