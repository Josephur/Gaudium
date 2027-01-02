//! Shared description, host reference, and packed device layout for 4-bit block-scaled weight
//! formats on Direct: **NVFP4** (Inkling 2: E2M1 codes, UE4M3 scale per 16 values, per-expert
//! outer factor) and **MXFP4** (NemoChonk / OCP MX v1.0: E2M1 codes, UE8M0 power-of-two scale per
//! 32 values, no outer factor).
//!
//! Both formats share the same 16-entry E2M1 code table and the same 256-row tiled on-card code
//! layout `[256, K/2, N/256, E]` (`U8`) read by Gaudi 2 TPC `SW_UNPACK | SW_UNPCK_4_TO_8` loads.
//! For MXFP4, codes (`4.0` bits/weight) and UE8M0 scales (`0.25` bits/weight) stay packed in HBM
//! (`4.25` bits/weight, identical to the checkpoint size) and are unpacked bit-for-bit on the
//! device with exact preservation of `+0.0`, `-0.0`, subnormals (`scale = 0`), infinities
//! (`scale >= 252` with large magnitudes), and the reserved NaN scale (`scale = 255`).


use std::path::Path;

use crate::fp8::f32_to_bf16_rne;
use crate::safetensors::SafetensorsStore;

mod live;
mod pack;
mod v2_fp8;
#[cfg(test)]
mod tests;

pub use live::{
    pack_mxfp4_live_w1_into, pack_mxfp4_live_w2_tile_into, round_d_exp_live,
    scan_mxfp4_live_expert, v2_w2_chunks_shift, LiveExpertScan, V2_MAX_RELU2_DIM,
    V2_W2_TAIL_PAIRS,
};
pub use pack::{
    mxfp4_tiled_code_pos, mxfp4_tiled_scale_pos, pack_mxfp4_expert_into,
    pack_mxfp4_gguf_expert_into, pack_mxfp4_safetensors_experts, pack_mxfp4_stacked,
    pack_mxfp4_tile_codes, pack_mxfp4_tile_scales, unpack_tiled_mxfp4_to_kn_bf16,
};
pub(crate) use v2_fp8::{append_w2_corrections, check_w2_corrections};
pub use v2_fp8::{pack_mxfp4_v2_fp8_expert, V2Fp8ExpertPacked, V2W2OvfEntry};
#[cfg(test)]
use live::compute_v2_l_live4_and_ovf_count;

/// Element code table shared by NVFP4 and MXFP4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum W4CodeKind {
    /// IEEE-like 4-bit float: 1 sign bit, 2 exponent bits (bias 1), 1 mantissa bit.
    E2M1,
}

/// Per-block scale encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum W4ScaleKind {
    /// 8-bit E4M3 float (bias 7, no infinities) per 16 values, multiplied by a per-expert f32
    /// outer factor (NVFP4).
    Ue4m3,
    /// 8-bit unsigned power-of-two exponent `2^(s - 127)` for `s in 0..=254`, and reserved `NaN`
    /// for `s == 255`, per 32 values (OCP MX v1.0 MXFP4).
    Ue8m0,
}

/// Packing order of two 4-bit codes within a byte in a checkpoint file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NibbleOrder {
    /// OCP MX / safetensors convention: byte `j` holds even element `2*j` in bits `0..3` (low
    /// nibble) and odd element `2*j + 1` in bits `4..7` (high nibble).
    Interleaved,
    /// GGUF `MXFP4` / `NVFP4` convention: within a block of `B` elements (`B/2` bytes), low
    /// nibbles hold elements `0..B/2` and high nibbles hold elements `B/2..B`.
    SplitHalf,
}

/// Single shared description of a 4-bit block-scaled weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct W4Format {
    pub code: W4CodeKind,
    pub scale: W4ScaleKind,
    /// Number of consecutive weights sharing one block scale (`16` for NVFP4, `32` for MXFP4).
    pub block_len: u64,
    /// Whether an extra per-expert `f32` outer factor multiplies the block scales.
    pub has_expert_factor: bool,
}

impl W4Format {
    /// Inkling 2 NVFP4: E2M1 codes, UE4M3 scale per 16 weights, per-expert outer factor.
    pub const NVFP4: Self = Self {
        code: W4CodeKind::E2M1,
        scale: W4ScaleKind::Ue4m3,
        block_len: 16,
        has_expert_factor: true,
    };

    /// OCP MX v1.0 MXFP4: E2M1 codes, UE8M0 power-of-two scale per 32 weights, no outer factor.
    pub const MXFP4: Self = Self {
        code: W4CodeKind::E2M1,
        scale: W4ScaleKind::Ue8m0,
        block_len: 32,
        has_expert_factor: false,
    };

    /// Bytes per stored on-card scale element (`2` for NVFP4 pre-multiplied F16 scales, `1` for
    /// native MXFP4 U8 UE8M0 scales).
    pub const fn device_scale_bytes(self) -> u64 {
        match self.scale {
            W4ScaleKind::Ue4m3 => 2,
            W4ScaleKind::Ue8m0 => 1,
        }
    }

    /// Packed code bytes of one row of `cols` weights (`cols / 2`), if `cols` is a positive
    /// multiple of `block_len`.
    // TODO(proof #1217): Some(b) => cols > 0 && cols % block_len == 0 && b * 2 == cols.
    pub const fn row_code_bytes(self, cols: u64) -> Option<u64> {
        if cols == 0 || cols % self.block_len != 0 {
            return None;
        }
        Some(cols / 2)
    }

    /// Scale bytes of one row of `cols` weights (`cols / block_len`), if `cols` is a positive
    /// multiple of `block_len`.
    // TODO(proof #1217): Some(s) => cols > 0 && s * block_len == cols.
    pub const fn row_scale_bytes(self, cols: u64) -> Option<u64> {
        if cols == 0 || cols % self.block_len != 0 {
            return None;
        }
        Some(cols / self.block_len)
    }

    /// Exact checkpoint `(code_bytes, scale_bytes)` for one `[rows, cols]` matrix.
    // TODO(proof #1217): checked multiplication with no overflow; total packed bytes
    // equal `rows * (cols / 2 + cols / block_len)`.
    pub const fn matrix_bytes(self, rows: u64, cols: u64) -> Option<(u64, u64)> {
        if rows == 0 {
            return None;
        }
        let Some(rb) = self.row_code_bytes(cols) else {
            return None;
        };
        let Some(rs) = self.row_scale_bytes(cols) else {
            return None;
        };
        let Some(cb) = rows.checked_mul(rb) else {
            return None;
        };
        let Some(sb) = rows.checked_mul(rs) else {
            return None;
        };
        Some((cb, sb))
    }

    /// Extents of the shared 256-row tiled on-card pools for `experts` matrices of shape
    /// `[out_rows, in_cols]` (non-paired linear layout: `tiles = out_rows / 256`).
    pub fn tiled_extents(
        self,
        out_rows: u64,
        in_cols: u64,
        experts: u64,
    ) -> Result<W4TiledExtents, String> {
        if out_rows == 0 || out_rows % 256 != 0 {
            return Err(format!(
                "tiled W4 layout requires non-zero out_rows % 256 == 0, got {out_rows}"
            ));
        }
        self.tiled_extents_with_tiles(out_rows / 256, in_cols, experts)
    }

    /// Extents of the shared 256-row tiled on-card pools given an explicit `tiles` count (also
    /// covers paired gate+up tiles where each tile holds 128 gate + 128 up rows).
    // TODO(proof #1217): code_bytes == 256 * (in_cols / 2) * tiles * experts and
    // scale_bytes == 256 * (in_cols / block_len) * tiles * experts * device_scale_bytes, with
    // every intermediate multiplication overflow-checked and 128-byte aligned per column slice.
    pub fn tiled_extents_with_tiles(
        self,
        tiles: u64,
        in_cols: u64,
        experts: u64,
    ) -> Result<W4TiledExtents, String> {
        if tiles == 0 || experts == 0 {
            return Err(format!(
                "tiled W4 extents require non-zero tiles and experts, got tiles={tiles} experts={experts}"
            ));
        }
        let inner_cols = self.row_code_bytes(in_cols).ok_or_else(|| {
            format!(
                "tiled W4 layout requires non-zero in_cols % {} == 0, got {in_cols}",
                self.block_len
            )
        })?;
        let nblk = self
            .row_scale_bytes(in_cols)
            .ok_or_else(|| format!("invalid W4 block count for in_cols={in_cols}"))?;
        let code_bytes = 256u64
            .checked_mul(inner_cols)
            .and_then(|v| v.checked_mul(tiles))
            .and_then(|v| v.checked_mul(experts))
            .ok_or_else(|| "tiled W4 code pool byte size overflows u64".to_string())?;
        let scale_elem_bytes = self.device_scale_bytes();
        let scale_bytes = 256u64
            .checked_mul(nblk)
            .and_then(|v| v.checked_mul(tiles))
            .and_then(|v| v.checked_mul(experts))
            .and_then(|v| v.checked_mul(scale_elem_bytes))
            .ok_or_else(|| "tiled W4 scale pool byte size overflows u64".to_string())?;
        let total_bytes = code_bytes
            .checked_add(scale_bytes)
            .ok_or_else(|| "tiled W4 total byte size overflows u64".to_string())?;
        Ok(W4TiledExtents {
            format: self,
            tiles,
            in_cols,
            experts,
            blk: self.block_len,
            nblk,
            inner_cols,
            code_dims: [256, inner_cols, tiles, experts],
            scale_dims: [256, nblk, tiles, experts],
            scale_elem_bytes,
            code_bytes,
            scale_bytes,
            total_bytes,
        })
    }
}

/// Checked dimensions and exact byte extents of one layer's tiled 4-bit code and scale pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct W4TiledExtents {
    pub format: W4Format,
    pub tiles: u64,
    pub in_cols: u64,
    pub experts: u64,
    pub blk: u64,
    pub nblk: u64,
    pub inner_cols: u64,
    /// `[256, in_cols / 2, tiles, experts]` of `U8` (dim 0 fastest).
    pub code_dims: [u64; 4],
    /// `[256, in_cols / blk, tiles, experts]` of `F16` (NVFP4) or `U8` (MXFP4).
    pub scale_dims: [u64; 4],
    pub scale_elem_bytes: u64,
    pub code_bytes: u64,
    pub scale_bytes: u64,
    pub total_bytes: u64,
}

impl W4TiledExtents {
    /// Bytes of one expert's packed code slice (`code_bytes / experts`).
    pub const fn expert_code_bytes(self) -> u64 {
        self.code_bytes / self.experts
    }

    /// Bytes of one expert's packed scale slice (`scale_bytes / experts`).
    pub const fn expert_scale_bytes(self) -> u64 {
        self.scale_bytes / self.experts
    }

    /// Logical output rows (`256 * tiles`).
    pub const fn out_rows(self) -> u64 {
        256 * self.tiles
    }
}

/// Exact E2M1 values for all 16 codes, preserving `-0.0` at code `8`.
pub const E2M1_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// E2M1 values mapping code `8` (`-0.0`) to `+0.0`, used by Inkling 2's NVFP4 host decode so that
/// every source of one model produces the same byte image.
pub const E2M1_POS_ZERO_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Doubled integer E2M1 values (`int8(2 * E2M1)`) for the Inkling 2 `ik_w4_*` `v_i8_mac` kernels.
pub const E2M1_INT2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// 256-byte `int8(2 * E2M1)` LUT replicated across all 16-byte SIMD groups for `gaudium_ik_w4_*`.
pub fn e2m1_int2_lut_256() -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    for _ in 0..16 {
        for &v in &E2M1_INT2 {
            out.push(v as u8);
        }
    }
    out
}

/// Value of an 8-bit float with 4 exponent and 3 mantissa bits (bias 7, no infinities; NVFP4).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = i32::from((b >> 3) & 0xF);
    let m = f32::from(b & 7);
    if e == 0xF && (b & 7) == 7 {
        return f32::NAN;
    }
    let mag = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    sign * mag
}

/// Precomputed 256-entry table of [`e4m3_to_f32`].
pub fn e4m3_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (b, v) in t.iter_mut().enumerate() {
        *v = e4m3_to_f32(b as u8);
    }
    t
}

/// Decodes one row of NVFP4 codes (low nibble = even element, high nibble = odd element) with one
/// UE4M3 scale per 16 values and the expert's outer factor, to little-endian BF16 bytes.
pub fn decode_nvfp4_row_bf16(
    codes: &[u8],
    scales: &[u8],
    factor: f32,
    f8: &[f32; 256],
    out: &mut [u8],
) {
    for (bi, &sb) in scales.iter().enumerate() {
        let s = f8[sb as usize];
        for k in 0..8 {
            let byte = codes[bi * 8 + k];
            let lo = (E2M1_POS_ZERO_F32[(byte & 15) as usize] * s) * factor;
            let hi = (E2M1_POS_ZERO_F32[(byte >> 4) as usize] * s) * factor;
            let o = (bi * 16 + 2 * k) * 2;
            out[o..o + 2].copy_from_slice(&f32_to_bf16_rne(lo).to_le_bytes());
            out[o + 2..o + 4].copy_from_slice(&f32_to_bf16_rne(hi).to_le_bytes());
        }
    }
}

/// Canonical quiet NaN bit pattern used for reserved UE8M0 scale `255` (`0xFF`).
pub const MXFP4_QNAN_F32_BITS: u32 = 0x7FC0_0000;
/// Canonical quiet NaN bit pattern in BF16 for reserved UE8M0 scale `255` (`0xFF`).
pub const MXFP4_QNAN_BF16_BITS: u16 = 0x7FC0;

/// Exact OCP MX v1.0 UE8M0 scale byte -> IEEE-754 `f32`:
/// - `s == 0`: `2^-127` (exact f32 subnormal `0x0040_0000`)
/// - `1 <= s <= 254`: `2^(s - 127)` (exact normal `s << 23`)
/// - `s == 255`: reserved `NaN` (`0x7FC0_0000`)
#[inline]
pub fn ue8m0_to_f32(s: u8) -> f32 {
    match s {
        0 => f32::from_bits(0x0040_0000),
        1..=254 => f32::from_bits(u32::from(s) << 23),
        255 => f32::from_bits(MXFP4_QNAN_F32_BITS),
    }
}

/// Plain IEEE-754 `f32` reference for one MXFP4 `(code, scale)` pair (`code` in `0..16`, `scale`
/// in `0..=255`). Preserves `-0.0` for `code == 8` with `scale < 255`, subnormals at `scale <= 1`,
/// `±Inf` on overflow at `scale >= 252`, and canonical qNaN (`0x7FC0_0000`) for `scale == 255`
/// (including `±0.0 * NaN`).
#[inline]
pub fn mxfp4_value_f32(code: u8, scale: u8) -> f32 {
    if scale == 255 {
        return f32::from_bits(MXFP4_QNAN_F32_BITS);
    }
    let v = E2M1_F32[(code & 0x0F) as usize] * ue8m0_to_f32(scale);
    if v.is_nan() {
        f32::from_bits(MXFP4_QNAN_F32_BITS)
    } else {
        v
    }
}

/// Bit-exact BF16 bit pattern for one MXFP4 `(code, scale)` pair using pure integer bit operations.
///
/// This is the exact formula implemented in `kernels/tpc/mxfp4_common.h`: no floating-point
/// denormal flushing, no FP16 exponent truncation, bit-exact against `f32_to_bf16_rne(mxfp4_value_f32)`
/// across all `16 * 256 = 4,096` combinations.
// TODO(proof #1217): for every code in 0..16 and scale in 0..=255, the returned u16 equals
// the exact BF16 encoding of `E2M1_F32[code] * ue8m0_to_f32(scale)` (with canonical qNaN 0x7FC0 for
// scale == 255, signed zero for code in {0, 8}, exact subnormals for raw_exp <= 0, and signed Inf
// for raw_exp >= 255).
#[inline]
pub const fn mxfp4_value_bf16_bits(code: u8, scale: u8) -> u16 {
    if scale == 255 {
        return MXFP4_QNAN_BF16_BITS;
    }
    let c = (code & 0x0F) as u16;
    let sign = (c & 8) << 12;
    let mag = c & 7;
    if mag == 0 {
        return sign;
    }
    let raw_exp = (scale as i16) + ((mag >> 1) as i16) - 1;
    let mant: u16 = if mag > 1 && (mag & 1) != 0 { 0x0040 } else { 0 };
    let body: u16 = if raw_exp >= 255 {
        0x7F80
    } else if raw_exp >= 1 {
        ((raw_exp as u16) << 7) | mant
    } else if raw_exp == 0 {
        0x0040 | (mant >> 1)
    } else {
        // raw_exp == -1: only possible for scale == 0, mag == 1 (0.5 * 2^-127 = 2^-128).
        0x0020
    };
    sign | body
}

/// Extracts the 4-bit code of element `col` from a single MXFP4 row `codes` of `cols / 2` bytes
/// under `order`.
#[inline]
pub fn extract_mxfp4_nibble(codes: &[u8], col: usize, order: NibbleOrder) -> u8 {
    match order {
        NibbleOrder::Interleaved => (codes[col >> 1] >> (4 * (col & 1))) & 0x0F,
        NibbleOrder::SplitHalf => {
            let blk = col >> 5;
            let in_blk = col & 31;
            let byte = codes[blk * 16 + (in_blk & 15)];
            if in_blk < 16 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            }
        }
    }
}

/// Plain reference decoder for one MXFP4 row to `f32`.
pub fn decode_mxfp4_row_f32(
    codes: &[u8],
    scales: &[u8],
    order: NibbleOrder,
    out: &mut [f32],
) -> Result<(), String> {
    let cols = out.len();
    let Some(rb) = W4Format::MXFP4.row_code_bytes(cols as u64) else {
        return Err(format!(
            "MXFP4 row length {cols} must be a positive multiple of 32"
        ));
    };
    let rs = cols / 32;
    if codes.len() != rb as usize || scales.len() != rs {
        return Err(format!(
            "MXFP4 row lengths mismatch: codes={} (need {rb}), scales={} (need {rs}) for cols={cols}",
            codes.len(),
            scales.len()
        ));
    }
    for col in 0..cols {
        let code = extract_mxfp4_nibble(codes, col, order);
        out[col] = mxfp4_value_f32(code, scales[col >> 5]);
    }
    Ok(())
}

/// Plain reference decoder for one MXFP4 row to BF16 (`u16` bit patterns).
pub fn decode_mxfp4_row_bf16(
    codes: &[u8],
    scales: &[u8],
    order: NibbleOrder,
    out_bf16: &mut [u16],
) -> Result<(), String> {
    let cols = out_bf16.len();
    let Some(rb) = W4Format::MXFP4.row_code_bytes(cols as u64) else {
        return Err(format!(
            "MXFP4 row length {cols} must be a positive multiple of 32"
        ));
    };
    let rs = cols / 32;
    if codes.len() != rb as usize || scales.len() != rs {
        return Err(format!(
            "MXFP4 row lengths mismatch: codes={} (need {rb}), scales={} (need {rs}) for cols={cols}",
            codes.len(),
            scales.len()
        ));
    }
    for col in 0..cols {
        let code = extract_mxfp4_nibble(codes, col, order);
        out_bf16[col] = mxfp4_value_bf16_bits(code, scales[col >> 5]);
    }
    Ok(())
}

/// Exact HBM accounting for one MXFP4 expert projection (or layer) plus any bounded unpacked
/// working slots (never expanding all `experts` at load).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp4MemoryPlan {
    pub packed_code_bytes: u64,
    pub packed_scale_bytes: u64,
    pub unpacked_scratch_bytes: u64,
    pub total_bytes: u64,
    pub full_bf16_bytes: u64,
}

impl Mxfp4MemoryPlan {
    /// Plans memory for one `[out_rows, in_cols]` expert projection across `experts` experts,
    /// keeping all experts packed in HBM and budgeting `unpacked_slots` temporary unpacked BF16
    /// matrices (`0` when running direct TPC GEMV, or a bounded chunk / SRAM window for MME).
    // TODO(proof #1217): total_bytes == packed_code_bytes + packed_scale_bytes +
    // unpacked_scratch_bytes with no overflow; packed_code_bytes + packed_scale_bytes equals
    // `experts * out_rows * in_cols * 17 / 32`.
    pub fn plan(
        out_rows: u64,
        in_cols: u64,
        experts: u64,
        unpacked_slots: u64,
        unpacked_elem_bytes: u64,
    ) -> Result<Self, String> {
        let ext = W4Format::MXFP4.tiled_extents(out_rows, in_cols, experts)?;
        let unpacked_scratch_bytes = unpacked_slots
            .checked_mul(out_rows)
            .and_then(|v| v.checked_mul(in_cols))
            .and_then(|v| v.checked_mul(unpacked_elem_bytes))
            .ok_or_else(|| "MXFP4 unpacked scratch bytes overflow u64".to_string())?;
        let total_bytes = ext
            .total_bytes
            .checked_add(unpacked_scratch_bytes)
            .ok_or_else(|| "MXFP4 memory plan total overflows u64".to_string())?;
        let full_bf16_bytes = experts
            .checked_mul(out_rows)
            .and_then(|v| v.checked_mul(in_cols))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "MXFP4 full BF16 byte count overflows u64".to_string())?;
        Ok(Self {
            packed_code_bytes: ext.code_bytes,
            packed_scale_bytes: ext.scale_bytes,
            unpacked_scratch_bytes,
            total_bytes,
            full_bf16_bytes,
        })
    }

    /// Combines two plans (e.g. `w1` + `w2` of one layer, or multiple layers sharing one scratch
    /// buffer when `share_scratch` is true).
    pub fn combine(self, other: Self, share_scratch: bool) -> Result<Self, String> {
        let packed_code_bytes = self
            .packed_code_bytes
            .checked_add(other.packed_code_bytes)
            .ok_or("packed_code_bytes overflow")?;
        let packed_scale_bytes = self
            .packed_scale_bytes
            .checked_add(other.packed_scale_bytes)
            .ok_or("packed_scale_bytes overflow")?;
        let unpacked_scratch_bytes = if share_scratch {
            self.unpacked_scratch_bytes.max(other.unpacked_scratch_bytes)
        } else {
            self.unpacked_scratch_bytes
                .checked_add(other.unpacked_scratch_bytes)
                .ok_or("unpacked_scratch_bytes overflow")?
        };
        let total_bytes = packed_code_bytes
            .checked_add(packed_scale_bytes)
            .and_then(|v| v.checked_add(unpacked_scratch_bytes))
            .ok_or("total_bytes overflow")?;
        let full_bf16_bytes = self
            .full_bf16_bytes
            .checked_add(other.full_bf16_bytes)
            .ok_or("full_bf16_bytes overflow")?;
        Ok(Self {
            packed_code_bytes,
            packed_scale_bytes,
            unpacked_scratch_bytes,
            total_bytes,
            full_bf16_bytes,
        })
    }
}

/// Helper for tests and tooling: opens a directory containing safetensors files and verifies an
/// MXFP4 expert tensor pair exists with expected shape and dtype.
pub fn inspect_mxfp4_pair(
    dir: &Path,
    code_name: &str,
    scale_name: &str,
    out_rows: u64,
    in_cols: u64,
) -> Result<(u64, u64), String> {
    let store = SafetensorsStore::open(dir).map_err(|e| format!("open safetensors: {e}"))?;
    let rb = W4Format::MXFP4
        .row_code_bytes(in_cols)
        .ok_or_else(|| format!("in_cols {in_cols} not divisible by 32"))?;
    let rs = W4Format::MXFP4
        .row_scale_bytes(in_cols)
        .ok_or_else(|| format!("in_cols {in_cols} not divisible by 32"))?;
    let cm = store
        .get(code_name)
        .map_err(|e| format!("missing {code_name}: {e}"))?;
    let sm = store
        .get(scale_name)
        .map_err(|e| format!("missing {scale_name}: {e}"))?;
    if cm.dtype != "U8" || cm.shape != [out_rows, rb] {
        return Err(format!("bad codes {code_name}: {} {:?}", cm.dtype, cm.shape));
    }
    if sm.dtype != "U8" || sm.shape != [out_rows, rs] {
        return Err(format!("bad scales {scale_name}: {} {:?}", sm.dtype, sm.shape));
    }
    Ok((out_rows * rb, out_rows * rs))
}
