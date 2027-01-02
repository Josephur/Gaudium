//! The K/V cache in BF16 or FP8: bytes per row, scale rows, and which caches take the chosen format.
//!
//! K/V cache element type (BF16 or FP8) and the FP8 scale rules of the trunk's attention.
//!
//! Multipliers are powers of two, written as f32 exponent fields: a field e stands for 2^(e - 127).
//! A tensor whose largest magnitude has exponent field `a`, scaled by 2^(e - 127), has its largest
//! magnitude at exponent field a + e - 127; the FP8 format's largest finite value has exponent field
//! f (Gaudi 2 E4M3: 240 = 1.875 * 2^7, f = 134). With top = f + 127, a + e <= top - margin and
//! margin >= 1 puts the scaled maximum below 2^(f - 127), which the format holds without saturation
//! (still rounded to its 3 mantissa bits). f is a parameter of the rules, not a constant of them:
//! 134 holds for the default exponent bias of the format.

use crate::{kv8_vpos, lane128, lane256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    KvBf16,
    KvFp8,
    KvK8v4,
}

/// Bytes of one K cache element (for symmetric dtypes, also one V element; for asymmetric
/// `KvK8v4`, use `kv_k_row_bytes` / `kv_v_code_row_bytes` / `kv_v_scale_row_bytes`).
#[inline]
pub fn kv_elem_bytes(d: KvDtype) -> u64 {
    match d {
        KvDtype::KvBf16 => 2_u64,
        KvDtype::KvFp8 => 1_u64,
        KvDtype::KvK8v4 => 1_u64,
    }
}

#[inline]
pub fn kv_is_fp8(d: KvDtype) -> bool {
    match d {
        KvDtype::KvBf16 => false,
        KvDtype::KvFp8 => true,
        KvDtype::KvK8v4 => false,
    }
}

#[inline]
pub fn kv_is_k8v4(d: KvDtype) -> bool {
    match d {
        KvDtype::KvBf16 => false,
        KvDtype::KvFp8 => false,
        KvDtype::KvK8v4 => true,
    }
}

/// Whether the attention layer runs FP8 Q/K GEMMs and carries a per-layer Q/K scale table.
#[inline]
pub fn kv_uses_fp8_qk(d: KvDtype) -> bool {
    match d {
        KvDtype::KvBf16 => false,
        KvDtype::KvFp8 => true,
        KvDtype::KvK8v4 => true,
    }
}

/// Bytes of one position of one layer's K (or symmetric V) cache: `heads` rows of `width` elements.
#[inline]
pub fn kv_row_bytes(heads: u64, width: u64, d: KvDtype) -> u64 {
    ((heads).checked_mul(width).expect("a number past 64 bits")).checked_mul(kv_elem_bytes(d)).expect("a number past 64 bits")
}

/// Asymmetric per-position cache bytes: K cache row, V code row, V scale row, V total, and K+V pair.
#[inline]
pub fn kv_k_row_bytes(heads: u64, width: u64, d: KvDtype) -> u64 {
    match d {
        KvDtype::KvBf16 => ((heads).checked_mul(width).expect("a number past 64 bits")).checked_mul(2_u64).expect("a number past 64 bits"),
        KvDtype::KvFp8 => (heads).checked_mul(width).expect("a number past 64 bits"),
        KvDtype::KvK8v4 => (heads).checked_mul(width).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn kv_v_code_row_bytes(heads: u64, width: u64, d: KvDtype) -> u64 {
    match d {
        KvDtype::KvBf16 => ((heads).checked_mul(width).expect("a number past 64 bits")).checked_mul(2_u64).expect("a number past 64 bits"),
        KvDtype::KvFp8 => (heads).checked_mul(width).expect("a number past 64 bits"),
        KvDtype::KvK8v4 => (heads).checked_mul({ let __a = width; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn kv_v_scale_row_bytes(heads: u64, width: u64, group_size: u64, scale_bytes: u64, d: KvDtype) -> u64 {
    match d {
        KvDtype::KvBf16 => 0_u64,
        KvDtype::KvFp8 => 0_u64,
        KvDtype::KvK8v4 => ((heads).checked_mul({ let __a = width; let __b = group_size; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")).checked_mul(scale_bytes).expect("a number past 64 bits"),
    }
}

/// The dtype of one attention cache. Only a cache whose graphs have the FP8 attention kernels and
/// a scale table (`fp8_reader`: today the trunk's) takes the configured dtype; every other one (an
/// MTP head's own cache) is read by BF16 graphs and stays BF16.
#[inline]
pub fn kv_layer_dtype(fp8_reader: bool, cfg: KvDtype) -> KvDtype {
    match fp8_reader {
        true => cfg,
        false => KvDtype::KvBf16,
    }
}

/// Whether an engine takes a load's K/V setting: BF16 always, FP8 / k8v4 only an engine whose graphs
/// have the FP8 attention kernels and scale tables (`fp8_attention`: today the Qwen3.5 / 3.8 engine's).
/// Any other engine refuses a compressed KV setting instead of running BF16 caches under it.
#[inline]
pub fn kv_setting_taken(fp8_attention: bool, cfg: KvDtype) -> bool {
    match fp8_attention {
        true => true,
        false => (!(kv_uses_fp8_qk(cfg))),
    }
}

/// Whether an engine with `fp8_attention` and `k8v4_attention` kernel capabilities accepts `cfg`.
/// Distinguishes engines with FP8 KV only (e.g. Inkling 2) from engines with k8v4 kernels as well.
#[inline]
pub fn kv_engine_setting_taken(fp8_attention: bool, k8v4_attention: bool, cfg: KvDtype) -> bool {
    ((kv_setting_taken(fp8_attention, cfg)) && ((((!(kv_is_k8v4(cfg)))) || (k8v4_attention))))
}

/// Rows of the blocks a cache's V rows are permuted in: BF16 and k8v4 (BF16 P softmax) inside
/// 128-row blocks, FP8 inside 256-row blocks (one FP8 vector of P per 256 positions). A copy of
/// whole row ranges (the host-RAM tier) moves whole blocks, or V rows of neighbouring ranges mix.
#[inline]
pub fn kv_vperm_rows(d: KvDtype) -> u64 {
    match d {
        KvDtype::KvBf16 => 128_u64,
        KvDtype::KvFp8 => 256_u64,
        KvDtype::KvK8v4 => 128_u64,
    }
}

/// Whether a prefill tile whose form asks for the half-width core (`asked`: BF16 scores and the
/// core's own V relayout of a BF16 cache) builds it on a cache of dtype `d`. The core reads BF16
/// caches only, so a tile on an FP8 or k8v4 cache builds the full-width core instead.
#[inline]
pub fn kv_half_core_taken(asked: bool, d: KvDtype) -> bool {
    match d {
        KvDtype::KvBf16 => asked,
        KvDtype::KvFp8 => false,
        KvDtype::KvK8v4 => false,
    }
}

/// The rows a prefill tile asked for with `rows` rows (an explicit width or a candidate) takes on a
/// trunk cache of dtype `d`: a BF16 cache as asked, a compressed cache at most `fp8_max` rows.
#[inline]
pub fn kv_tile_rows(rows: u64, d: KvDtype, fp8_max: u64) -> u64 {
    match d {
        KvDtype::KvBf16 => rows,
        KvDtype::KvFp8 => (rows).min(fp8_max),
        KvDtype::KvK8v4 => (rows).min(fp8_max),
    }
}

/// One cache row of a head is one FP8 vector (`head_dim == row`, the kernels' vector width), and
/// the scale table keeps `slots` entries per kind, one per kv group: 1 <= nkv <= slots.
#[inline]
pub fn kv8_shape_ok(head_dim: u64, nkv: u64, row: u64, slots: u64) -> bool {
    ((((head_dim) == (row))) && (((((nkv) > (0_u64))) && (((nkv) <= (slots))))))
}

/// The multiplier exponent for a tensor whose largest magnitude has exponent field `a`: the largest
/// e with a + e <= top - margin, and at most `cap` (a tensor measured as all zero, or tiny, is not
/// blown up past it).
#[inline]
pub fn kv8_fit(a: u64, top: u64, margin: u64, cap: u64) -> u64 {
    (cap).min(((top).saturating_sub(margin)).saturating_sub(a))
}

/// The one V multiplier of a layer from its heads' own: every group's P keeps the same multiplier
/// because the kernels' softmax statistics carry one P x V scale per layer.
#[inline]
pub fn kv8_min4(a: u64, b: u64, c: u64, d: u64) -> u64 {
    ((a).min(b)).min((c).min(d))
}

/// Structural packing & alignment check for `k8v4` (packed 4-bit V codes + per-group V scales +
/// chunk-major VPERM blocks): even head_dim, exact scale-group partition, and chunk_rows a positive
/// multiple of vperm_block.
#[inline]
pub fn kv_k8v4_pack_ok(head_dim: u64, group_size: u64, chunk_rows: u64, vperm_block: u64) -> bool {
    ((((((head_dim) > (0_u64))) && ((({ let __a = head_dim; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((group_size) > (0_u64))) && ((({ let __a = head_dim; let __b = group_size; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((vperm_block) > (0_u64))) && (((chunk_rows) > (0_u64))))) && ((({ let __a = chunk_rows; let __b = vperm_block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))
}

/// The device row of channel c of a head's V projection. BF16 caches store a V row as the
/// projection wrote it, in the lane order of the deinterleaving loads (`lane128` / `lane256`). The
/// FP8 attention prep converts V through f32 and stores byte q of a row from channel
/// kv8_vpos(q) of the row it read, so the FP8 order is kv8_vpos after the lane order: the PV
/// GEMM then gives the attention output in the BF16 cache's channel order.
#[inline]
pub(crate) fn kv_wv_row_if(c: u64, narrow: bool, d: KvDtype) -> u64 {
    match (narrow, d) {
        (true, _) => lane128(c),
        (false, KvDtype::KvBf16) => lane256(c),
        (false, KvDtype::KvFp8) => kv8_vpos(lane256(c)),
        (false, KvDtype::KvK8v4) => lane256(c),
    }
}

#[inline]
pub fn kv_wv_row(c: u64, head_dim: u64, d: KvDtype) -> u64 {
    kv_wv_row_if(c, ((head_dim) == (128_u64)), d)
}

/// Byte offset of kv head g's batch in chunk ch of a cache laid out chunk by chunk, `nkv` batches
/// of `head` bytes per chunk.
#[inline]
pub fn kv_batch_off(ch: u64, g: u64, nkv: u64, head: u64) -> u64 {
    (((ch).checked_mul(nkv).expect("a number past 64 bits")).checked_add(g).expect("a number past 64 bits")).checked_mul(head).expect("a number past 64 bits")
}

/// A read of `len` bytes at offset `off` lies inside an allocation of `bytes` bytes (written so
/// that it cannot overflow).
#[inline]
pub fn kv_range_inside(off: u64, len: u64, bytes: u64) -> bool {
    ((((off) <= (bytes))) && (((len) <= ((bytes).saturating_sub(off)))))
}

/// Offset and length of a nonempty range of append-only rows within the backing buffer.
#[inline]
pub fn kv_rows_span(start: u64, count: u64, row_bytes: u64, bytes: u64) -> Result<(u64, u64), &'static str> {
    let off = start.checked_mul(row_bytes).ok_or("append-only slice offset overflow")?;
    let len = count.checked_mul(row_bytes).ok_or("append-only slice length overflow")?;
    if len == 0 || !kv_range_inside(off, len, bytes) {
        return Err("append-only slice exceeds cache buffer");
    }
    Ok((off, len))
}

/// Live alternating slot `(pos / chunk) % slots` and intra-chunk pending rows `pos % chunk`
/// (`0` on a chunk boundary, `1..chunk` inside a partial chunk) for `chunk > 0` and
/// `slots in 1..=2`.
#[inline]
pub const fn kv_chunk_slot(pos: u64, slots: u64, chunk: u64) -> Option<(u64, u64)> {
    if chunk == 0 || (slots != 1 && slots != 2) {
        return None;
    }
    let slot = if slots == 1 { 0 } else { (pos / chunk) % 2 };
    Some((slot, pos % chunk))
}

/// Offset and length of slot `slot` inside a buffer of `bytes` bytes evenly partitioned into
/// `slots` non-empty slots (`slots > 0`, `slot < slots`, `bytes > 0`, `bytes % slots == 0`).
/// Reuses `kv_rows_span`.
#[inline]
pub fn kv_slot_span(slot: u64, slots: u64, bytes: u64) -> Option<(u64, u64)> {
    if slots == 0 || slot >= slots || bytes == 0 || bytes % slots != 0 {
        return None;
    }
    kv_rows_span(slot, 1, bytes / slots, bytes).ok()
}

/// The bytes of the next copy of a read of `len` bytes with `done` of them copied, through a
/// staging buffer of `piece` bytes.
#[inline]
pub fn kv_piece_len(done: u64, len: u64, piece: u64) -> u64 {
    (piece).min((len).saturating_sub(done))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_chunk_slot_and_slot_span_bounds() {
        for (pos, slots, want) in [
            (0, 1, Some((0, 0))),
            (0, 2, Some((0, 0))),
            (1, 2, Some((0, 1))),
            (15, 2, Some((0, 15))),
            (16, 1, Some((0, 0))),
            (16, 2, Some((1, 0))),
            (17, 2, Some((1, 1))),
            (31, 2, Some((1, 15))),
            (32, 2, Some((0, 0))),
            (10_143, 2, Some((1, 15))),
            (10_144, 2, Some((0, 0))),
            (13_216, 2, Some((0, 0))),
            (13_262, 2, Some((0, 14))),
            (u64::MAX, 2, Some((1, 15))),
            (0, 0, None),
            (0, 3, None),
        ] {
            assert_eq!(kv_chunk_slot(pos, slots, 16), want, "pos={pos} slots={slots}");
        }
        assert_eq!(kv_chunk_slot(0, 2, 0), None);

        // Nano GDP spans: S (2 x 768 KiB), conv (16 x 198 KiB), KP (2 x 1344 KiB), P (2 x 384 KiB).
        for (slots, each) in [(2u64, 768 << 10), (16, 198 << 10), (2, 1344 << 10), (2, 384 << 10)] {
            let total = slots * each;
            for s in 0..slots {
                assert_eq!(kv_slot_span(s, slots, total), Some((s * each, each)));
            }
            assert_eq!(kv_slot_span(slots, slots, total), None);
            assert_eq!(kv_slot_span(0, slots, total + 1), None);
        }
        assert_eq!(kv_slot_span(0, 0, 128), None);
        assert_eq!(kv_slot_span(0, 1, 0), None);
        assert_eq!(kv_slot_span(0, 1, u64::MAX), Some((0, u64::MAX)));
    }
}
