//! Inkling 2 with FP8 weights, FP8 K/V cache and FP8 drafter: rows, lanes and the choice of layers.
//!
//! Inkling 2 FP8 weights, FP8 KV-cache layout/packing, and drafter FP8 layer/head
//! selection rules.
//! Every public function is called from `engine::inkling2`, `engine::inkling2::packer`,
//! `engine::inkling2::mtp`, or `engine::inkling2::fp8`.

use crate::{kv8_vpos128, lane128};

/// Requested precision mode for the Inkling 2 MTP drafter vocabulary head (`W_head`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkMtpHeadPrec {
    IkMtpHeadAuto,
    IkMtpHeadBf16,
    IkMtpHeadFp8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkHeadDecision {
    IkHeadBf16,
    IkHeadFp8,
    IkHeadRefuseNoLayers,
}

/// Decides whether the MTP drafter's vocabulary readout head runs in FP8 (`mtw_W_head`)
/// instead of sharing the trunk's 16-bit BF16 `W_head`.
#[inline]
pub fn ikf_decide_mtp_head(layers_fp8: bool, cal: bool, head_req: IkMtpHeadPrec) -> IkHeadDecision {
    match layers_fp8 {
        true => match cal {
        true => IkHeadDecision::IkHeadBf16,
        false => match head_req {
        IkMtpHeadPrec::IkMtpHeadAuto => IkHeadDecision::IkHeadBf16,
        IkMtpHeadPrec::IkMtpHeadBf16 => IkHeadDecision::IkHeadBf16,
        IkMtpHeadPrec::IkMtpHeadFp8 => IkHeadDecision::IkHeadFp8,
    },
    },
        false => match cal {
        true => IkHeadDecision::IkHeadBf16,
        false => match head_req {
        IkMtpHeadPrec::IkMtpHeadAuto => IkHeadDecision::IkHeadBf16,
        IkMtpHeadPrec::IkMtpHeadBf16 => IkHeadDecision::IkHeadBf16,
        IkMtpHeadPrec::IkMtpHeadFp8 => IkHeadDecision::IkHeadRefuseNoLayers,
    },
    },
    }
}

/// Minimum power-of-two ring slot count for sliding-window attention: 0 stays 0;
/// positive rings are raised to at least 256 slots under FP8 KV (one FP8 softmax chunk).
#[inline]
pub fn ikf_kv_ring_min(base_ring: u64, kv_fp8: bool) -> u64 {
    match base_ring {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; if kv_fp8 { ((1_u64).checked_add(p).expect("a number past 64 bits")).max(256_u64) } else { (1_u64).checked_add(p).expect("a number past 64 bits") } },
    }
}

#[inline]
pub(crate) fn ikf_kv_shape_ok_blk(head_dim: u64, ring: u64, chunk: u64, max_slots: u64, blk: u64) -> bool {
    ((((head_dim) == (128_u64))) && (((((((blk) <= (ring))) && (((((ring) <= (max_slots))) && ((({ let __a = ring; let __b = blk; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))) && (((((blk) <= (chunk))) && (((((chunk) <= (max_slots))) && ((({ let __a = chunk; let __b = blk; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))))
}

/// Validates head dimension, ring slots, and chunk size for BF16 or FP8 KV attention
/// within caller's `max_slots` capacity and block alignment (128 BF16 / 256 FP8).
#[inline]
pub fn ikf_kv_shape_ok(head_dim: u64, ring: u64, chunk: u64, max_slots: u64, kv_fp8: bool) -> bool {
    ikf_kv_shape_ok_blk(head_dim, ring, chunk, max_slots, if kv_fp8 { 256_u64 } else { 128_u64 })
}

/// Packing row for logical channel `c` of a V projection (per 128-channel head block):
/// under BF16 KV it matches `lane128`; under FP8 KV it composes `kv8_vpos128(lane128(c))`
/// so `PACK8_128` + `v_convert_f32_to_f8_all_b` places channels in split byte order `lane128`.
#[inline]
pub fn ikf_kv_v_row(c: u64, kv_fp8: bool) -> u64 {
    {
        let base = ({ let __a = c; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits");
        {
        let l = lane128(c);
        (base).checked_add(if kv_fp8 { kv8_vpos128(l.clone()) } else { l.clone() }).expect("a number past 64 bits")
    }
    }
}

/// Split f32 convolution tap index for natural channel `c` of the V projection (`L<l>_vcw`):
/// channel `c` moves to `ikf_kv_v_row(c, kv_fp8)`, so its split f32 lane is `lane128` of that row.
#[inline]
pub fn ikf_kv_vcw_lane(c: u64, kv_fp8: bool) -> u64 {
    {
        let base = ({ let __a = c; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits");
        {
        let l = lane128(c);
        {
        let vr = if kv_fp8 { kv8_vpos128(l.clone()) } else { l.clone() };
        (base).checked_add(lane128(vr)).expect("a number past 64 bits")
    }
    }
    }
}

/// Reference byte index produced by `PACK8_128(v1, v2)` + `v_convert_f32_to_f8_all_b`
/// on a single 128-channel row (`row < 128`): rows `< 64` land in `v1, v2`
/// (bytes `4 * (row / 2) + (row % 2)`, low two bytes of each 4-byte quad), rows `>= 64`
/// land in `v3, v4` (bytes `4 * ((row - 64) / 2) + 2 + ((row - 64) % 2)`, high two bytes).
#[inline]
pub(crate) fn ikf_st8_dst_if(row: u64, low: bool) -> u64 {
    match low {
        true => ((4_u64).checked_mul({ let __a = row; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")).checked_add({ let __a = row; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits"),
        false => {
        let r2 = (row).saturating_sub(64_u64);
        ((4_u64).checked_mul({ let __a = r2; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")).checked_add((2_u64).checked_add({ let __a = r2; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")).expect("a number past 64 bits")
    },
    }
}

#[inline]
pub fn ikf_st8_dst(row: u64) -> u64 {
    ikf_st8_dst_if(row, ((row) < (64_u64)))
}
