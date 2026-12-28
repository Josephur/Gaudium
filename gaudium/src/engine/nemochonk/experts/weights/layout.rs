//! Dense weight precision, cache-line alignment cursor, span slices, and FP8-143 packing.

use super::*;

/// Storage and execution precision for NemoChonk dense FFN (`-`) and MoE shared-expert matrices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DensePrecision {
    #[default]
    Bf16,
    /// Gaudi 2 `fp8_143` weights (`1 B/wt`) + per-output-channel exact power-of-two BF16 scales
    /// derived from stored UE8M0 `qscale_weight` (when present) and clamped for `FP8_MAX = 240.0`
    /// zero-clipping; activations are quantized dynamically per row with zero calibration tables.
    Fp8,
}

/// Aligns `n` up to a Gaudi 2 128-byte cache line with overflow checking.
// TODO(rusty-bends-overhaul): aligned_cl(n) >= n, aligned_cl(n) % CACHE_LINE == 0, no overflow.
#[inline]
pub(crate) fn aligned_cl(n: u64) -> Result<u64, String> {
    let rem = n % CACHE_LINE;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(CACHE_LINE - rem)
            .ok_or_else(|| format!("cache-line alignment overflow for {n} bytes"))
    }
}

/// Checked cursor for laying out cache-line-aligned HBM spans inside a parent buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayoutCursor {
    pub(super) used: u64,
}

impl LayoutCursor {
    pub(crate) const fn new() -> Self {
        Self { used: 0 }
    }

    /// Reserves `bytes` at the next 128-byte-aligned offset and returns `(offset, bytes)`.
    // TODO(rusty-bends-overhaul): returned ranges [offset, offset + bytes) are pairwise disjoint,
    // 128-byte aligned, and strictly below `self.used`.
    pub(crate) fn alloc(&mut self, bytes: u64) -> Result<(u64, u64), String> {
        let start = aligned_cl(self.used)?;
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| format!("HBM layout overflow adding {bytes} B at {start}"))?;
        self.used = aligned_cl(end)?;
        Ok((start, bytes))
    }

    pub(crate) const fn total_bytes(&self) -> u64 {
        self.used
    }
}

/// Relative `(offset, bytes)` placement of one tensor inside a block's resident weight slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanSlice {
    pub offset: u64,
    pub bytes: u64,
}

impl SpanSlice {
    pub fn bind(self, base: Span) -> Result<Span, String> {
        base.subspan(self.offset, self.bytes)
            .map_err(|e| format!("bind weight slice [{}+{}]: {e}", self.offset, self.bytes))
    }
}

/// Converts a BF16 `[out_rows, in_cols]` matrix to Gaudi 2 `fp8_143` (`FP8_MAX = 240.0`) with
/// per-output-channel exact power-of-two BF16 scales.
///
/// When `qscale_f32` is provided (Nano's stored per-32 UE8M0 `qscale_weight [out_rows, qscale_cols]`),
/// validates every stored scale is finite, positive, and a power of two, and derives each row's
/// Gaudi 2 scale from the stored row ceiling bumped up at most 1 power-of-two step if `amax_row`
/// falls in `(240, 448] * stored_max_q` (because Gaudi 2 `fp8_143` peaks at 240.0 vs E4M3FN 448.0).
/// Guarantees zero clipping and exact BF16 representation of every scale.
// TODO(rusty-bends-overhaul): every emitted scale is a finite power of two >= MIN_WEIGHT_SCALE
// (or 1.0 for near-zero rows), no fp8 code is NaN/Inf, and |W[r,c] / s_w[r]| <= 240.0.
pub fn pack_bf16_to_fp8_with_qscale(
    w_bf16_bytes: &[u8],
    qscale_f32_bytes: Option<&[u8]>,
    out_rows: usize,
    in_cols: usize,
    qscale_cols: usize,
) -> Result<(Vec<u8>, Vec<u16>), String> {
    let want_w_bytes = out_rows
        .checked_mul(in_cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or("FP8 weight byte overflow")?;
    if w_bf16_bytes.len() != want_w_bytes {
        return Err(format!(
            "FP8 pack weight bytes {} != expected {want_w_bytes} ([{out_rows}, {in_cols}] BF16)",
            w_bf16_bytes.len()
        ));
    }
    if let Some(qb) = qscale_f32_bytes {
        let want_q_bytes = out_rows
            .checked_mul(qscale_cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or("qscale byte overflow")?;
        if qb.len() != want_q_bytes {
            return Err(format!(
                "qscale_weight bytes {} != expected {want_q_bytes} ([{out_rows}, {qscale_cols}] F32)",
                qb.len()
            ));
        }
    }

    let mut w8 = vec![0u8; out_rows * in_cols];
    let mut scales_bf16 = vec![0u16; out_rows];
    for r in 0..out_rows {
        let row_bytes = &w_bf16_bytes[r * in_cols * 2..(r + 1) * in_cols * 2];
        let mut amax_bits = 0u16;
        for ch in row_bytes.chunks_exact(2) {
            let b = u16::from_le_bytes([ch[0], ch[1]]);
            amax_bits = amax_bits.max(b & 0x7FFF);
        }
        let amax = bf16_to_f32(amax_bits);
        if !amax.is_finite() {
            return Err(format!("row {r} of {out_rows} holds an infinite or NaN BF16 weight"));
        }

        // Exact zero-clip Gaudi 2 power-of-two scale from row amax.
        let need_sc = weight_scale_quotient(amax).map_or(1.0f32, pow2_ceil);
        let sc = if let Some(qb) = qscale_f32_bytes {
            let qrow = &qb[r * qscale_cols * 4..(r + 1) * qscale_cols * 4];
            let mut stored_max = 0.0f32;
            for ch in qrow.chunks_exact(4) {
                let q = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !q.is_finite() || q <= 0.0 {
                    return Err(format!("row {r}: invalid stored qscale_weight {q}"));
                }
                if (q.to_bits() & 0x007F_FFFF) != 0 {
                    return Err(format!(
                        "row {r}: stored qscale_weight {q} ({:#010x}) is not a UE8M0 power of two",
                        q.to_bits()
                    ));
                }
                stored_max = stored_max.max(q);
            }
            if weight_scale_quotient(amax).is_none() {
                1.0f32
            } else {
                // Start from stored UE8M0 ceiling; bump up if Gaudi 2's 240.0 cap needs 2*stored_max,
                // and enforce MIN_WEIGHT_SCALE floor.
                let base = stored_max.max(MIN_WEIGHT_SCALE);
                if amax <= FP8_MAX * base {
                    base
                } else {
                    need_sc.max(base)
                }
            }
        } else {
            need_sc
        };

        // Power-of-two f32 has zero mantissa bits -> exact in BF16.
        let sc_bf16 = f32_to_bf16_rne(sc);
        debug_assert_eq!(bf16_to_f32(sc_bf16).to_bits(), sc.to_bits());
        scales_bf16[r] = sc_bf16;

        let inv = 1.0f32 / sc;
        let dst = &mut w8[r * in_cols..(r + 1) * in_cols];
        for (c, ch) in row_bytes.chunks_exact(2).enumerate() {
            let v = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            dst[c] = f32_to_e4m3(v * inv);
        }
    }
    Ok((w8, scales_bf16))
}

/// Packs a contiguous row slice of a BF16 `[out_rows, in_cols]` matrix (without external `qscale`)
/// into Gaudi 2 `fp8_143` codes and/or per-row exact power-of-two BF16 scales directly into caller
/// buffers (`out_w8`, `out_scales_le`), 100% bit-identical to [`pack_bf16_to_fp8_with_qscale`] with
/// `qscale_f32_bytes = None`. Enables zero-copy streaming `direct_load::Pool::pack` uploads for
/// multi-gigabyte matrices such as `output.weight`.
// TODO(rusty-bends-overhaul): every row is checked finite, output lengths match out_rows * in_cols
// and out_rows * 2, every scale is a finite power of two >= MIN_WEIGHT_SCALE (or 1.0 for near-zero
// rows), and |W[r, c] / s_w[r]| <= 240.0.
pub fn pack_bf16_rows_fp8_into(
    w_bf16_bytes: &[u8],
    out_rows: usize,
    in_cols: usize,
    mut out_w8: Option<&mut [u8]>,
    mut out_scales_le: Option<&mut [u8]>,
) -> Result<(), String> {
    let want_w_bytes = out_rows
        .checked_mul(in_cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or("FP8 row slice byte overflow")?;
    if w_bf16_bytes.len() != want_w_bytes {
        return Err(format!(
            "FP8 row slice weight bytes {} != expected {want_w_bytes} ([{out_rows}, {in_cols}] BF16)",
            w_bf16_bytes.len()
        ));
    }
    if let Some(ref w8) = out_w8 {
        let want = out_rows.checked_mul(in_cols).ok_or("FP8 code len overflow")?;
        if w8.len() != want {
            return Err(format!("FP8 out_w8 len {} != expected {want}", w8.len()));
        }
    }
    if let Some(ref sc) = out_scales_le {
        let want = out_rows.checked_mul(2).ok_or("FP8 scale len overflow")?;
        if sc.len() != want {
            return Err(format!("FP8 out_scales_le len {} != expected {want}", sc.len()));
        }
    }
    for r in 0..out_rows {
        let row_bytes = &w_bf16_bytes[r * in_cols * 2..(r + 1) * in_cols * 2];
        let mut amax_bits = 0u16;
        for ch in row_bytes.chunks_exact(2) {
            let b = u16::from_le_bytes([ch[0], ch[1]]);
            amax_bits = amax_bits.max(b & 0x7FFF);
        }
        let amax = bf16_to_f32(amax_bits);
        if !amax.is_finite() {
            return Err(format!("row {r} of {out_rows} holds an infinite or NaN BF16 weight"));
        }
        let sc = weight_scale_quotient(amax).map_or(1.0f32, pow2_ceil);
        let sc_bf16 = f32_to_bf16_rne(sc);
        debug_assert_eq!(bf16_to_f32(sc_bf16).to_bits(), sc.to_bits());
        if let Some(ref mut sb) = out_scales_le {
            sb[r * 2..(r + 1) * 2].copy_from_slice(&sc_bf16.to_le_bytes());
        }
        if let Some(ref mut w8) = out_w8 {
            let inv = 1.0f32 / sc;
            let dst = &mut w8[r * in_cols..(r + 1) * in_cols];
            for (c, ch) in row_bytes.chunks_exact(2).enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                dst[c] = f32_to_e4m3(v * inv);
            }
        }
    }
    Ok(())
}

