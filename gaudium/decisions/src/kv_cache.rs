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

/// Whether every K/V cache buffer of dtype `d` shares one uniform row width (so a single-width
/// layout such as prefix parking can cover every buffer safely).
#[inline]
pub fn kv_uniform_row_layout(d: KvDtype) -> bool {
    (!(kv_is_k8v4(d)))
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

/// Reference, written plainly from the kernels and not tuned: the rows of one block of the attention
/// kernels' V-row permutation. `VPERM` (every BF16-P kernel that writes or reads V, including k8v4)
/// keeps a row inside its 128-row block, `VPERM8` (`attn_prep_gaudi2.c`, `kv_commit_gaudi2.c`)
/// inside its 256-row block. Only a kernel change moves these numbers.
#[inline]
pub fn kv_kernel_vperm_block(d: KvDtype) -> u64 {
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

/// A calibration lists the V maxima of `listed` kv heads for a layer whose model has `nkv`: the
/// table is the model's when they are the same count.
#[inline]
pub fn kv8_table_heads_ok(listed: u64, nkv: u64) -> bool {
    ((listed) == (nkv))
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

/// What a decode step reads the trunk's cache with: the non-speculative step (`KdPlain`), the
/// chain verify of a drafter's drafts (`KdChain`), a draft-tree verify (`KdTree`), or a form that
/// has not run on FP8 K/V (`KdOther`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDecode {
    KdPlain,
    KdChain,
    KdTree,
    KdOther,
}

/// Whether a decode form may run on FP8 K/V. The non-speculative form is the exactness reference
/// of every speculative one and always may. A speculative form may once it has run token-identical
/// to that reference on the card (text and images): today the chain verify. The rest are refused
/// with FP8 K/V until they have.
#[inline]
pub fn kv8_decode_ok(f: KvDecode) -> bool {
    match f {
        KvDecode::KdPlain => true,
        KvDecode::KdChain => true,
        KvDecode::KdTree => false,
        KvDecode::KdOther => false,
    }
}

/// Whether a model's family has run FP8 K/V on the card: the dense hybrids (DeltaNet layers
/// between the full-attention ones, no routed experts). A policy, like `kv8_decode_ok`: a family
/// joins once its FP8-K/V K=0 and its drafters have run on the card.
#[inline]
pub fn kv8_family_ok(moe: bool, n_linear: u64) -> bool {
    (((!(moe))) && (((n_linear) > (0_u64))))
}

/// Why a load configured for FP8 K/V is refused, or `KrNone` when it takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kv8Refusal {
    KrNone,
    KrCalibration,
    KrFamily,
    KrShape,
    KrDecode,
}

#[inline]
pub fn kv8_refusal(calibrating: bool, family: bool, shape: bool, decode: bool) -> Kv8Refusal {
    match calibrating {
        true => Kv8Refusal::KrCalibration,
        false => match family {
        false => Kv8Refusal::KrFamily,
        true => match shape {
        false => Kv8Refusal::KrShape,
        true => match decode {
        false => Kv8Refusal::KrDecode,
        true => Kv8Refusal::KrNone,
    },
    },
    },
    }
}

/// A load configured for FP8 K/V. A calibration load (`kv_cal`: the K/V maxima, `act_cal`: the
/// activation scales) measures the BF16 graphs its table is defined on; otherwise the model's
/// family, its heads (`kv8_shape_ok` with the kernels' `row` and the table's `slots`) and the
/// decode form it serves (`kv8_decode_ok`) decide.
#[inline]
pub fn kv8_load_check(kv_cal: bool, act_cal: bool, moe: bool, n_linear: u64, head_dim: u64, nkv: u64, row: u64, slots: u64, f: KvDecode) -> Kv8Refusal {
    kv8_refusal(((kv_cal) || (act_cal)), kv8_family_ok(moe, n_linear), kv8_shape_ok(head_dim, nkv, row, slots), kv8_decode_ok(f))
}

/// Structural packing & alignment check for `k8v4` (packed 4-bit V codes + per-group V scales +
/// chunk-major VPERM blocks): even head_dim, exact scale-group partition, and chunk_rows a positive
/// multiple of vperm_block.
#[inline]
pub fn kv_k8v4_pack_ok(head_dim: u64, group_size: u64, chunk_rows: u64, vperm_block: u64) -> bool {
    ((((((head_dim) > (0_u64))) && ((({ let __a = head_dim; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((group_size) > (0_u64))) && ((({ let __a = head_dim; let __b = group_size; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((vperm_block) > (0_u64))) && (((chunk_rows) > (0_u64))))) && ((({ let __a = chunk_rows; let __b = vperm_block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))
}

/// Decode forms supported by `k8v4`: plain K=0 decode (including parallel lanes) and validated
/// chain verify (DSpine, oracle chain). Draft-tree verify, DFlash2, MTP, and assistant drafters
/// (mapped to `KdTree` / `KdOther` by `decode_form`) are refused cleanly with `KrDecode`.
#[inline]
pub fn kv_k8v4_decode_ok(f: KvDecode) -> bool {
    match f {
        KvDecode::KdPlain => true,
        KvDecode::KdChain => true,
        KvDecode::KdTree => false,
        KvDecode::KdOther => false,
    }
}

/// Load gate for `k8v4`: refuses calibration loads, unsupported families, invalid head/pack shapes,
/// and unvalidated decode forms.
#[inline]
pub fn kv_k8v4_load_check(kv_cal: bool, act_cal: bool, moe: bool, n_linear: u64, head_dim: u64, nkv: u64, row: u64, slots: u64, group_size: u64, chunk_rows: u64, vperm_block: u64, f: KvDecode) -> Kv8Refusal {
    kv8_refusal(((kv_cal) || (act_cal)), kv8_family_ok(moe, n_linear), ((kv8_shape_ok(head_dim, nkv, row, slots)) && (kv_k8v4_pack_ok(head_dim, group_size, chunk_rows, vperm_block))), kv_k8v4_decode_ok(f))
}

/// Source of V scale bounds for FP8 KV (`--kv-cache fp8`): an explicit or present calibration file,
/// or deterministic calibration-free analytical Cauchy-Schwarz bounds from the model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvScaleMode {
    KsFile,
    KsAnalytical,
}

#[inline]
pub fn kv_scale_mode_select(explicit_file: bool, force_auto: bool, default_exists: bool) -> KvScaleMode {
    match explicit_file {
        true => KvScaleMode::KsFile,
        false => match force_auto {
        true => KvScaleMode::KsAnalytical,
        false => match default_exists {
        true => KvScaleMode::KsFile,
        false => KvScaleMode::KsAnalytical,
    },
    },
    }
}

/// The load takes FP8 K/V.
#[inline]
pub fn kv8_load_taken(r: Kv8Refusal) -> bool {
    match r {
        Kv8Refusal::KrNone => true,
        Kv8Refusal::KrCalibration => false,
        Kv8Refusal::KrFamily => false,
        Kv8Refusal::KrShape => false,
        Kv8Refusal::KrDecode => false,
    }
}

/// The device row of channel c of a head's V projection. BF16 caches store a V row as the
/// projection wrote it, in the lane order of the deinterleaving loads (`lane128` / `lane256`). The
/// FP8 attention prep converts V through f32 and stores byte q of a row from channel
/// kv8_vpos(q) of the row it read, so the FP8 order is kv8_vpos after the lane order: the PV
/// GEMM then gives the attention output in the BF16 cache's channel order.
#[inline]
pub fn kv_wv_row_if(c: u64, narrow: bool, d: KvDtype) -> u64 {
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

/// The bytes of the next copy of a read of `len` bytes with `done` of them copied, through a
/// staging buffer of `piece` bytes.
#[inline]
pub fn kv_piece_len(done: u64, len: u64, piece: u64) -> u64 {
    (piece).min((len).saturating_sub(done))
}
