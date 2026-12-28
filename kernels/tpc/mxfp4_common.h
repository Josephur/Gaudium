// mxfp4_common.h: shared bit-exact MXFP4 (E2M1 + UE8M0) decode and NemoChonk clamped squared-ReLU.
//
// Pure integer bit arithmetic for MXFP4 -> BF16 (128 lanes in parallel):
//   - zero FP32 denormal flushing, zero FP16 exponent range truncation
//   - bit-exact against IEEE-754 f32(E2M1[code] * ue8m0(scale)) -> bf16 across all 16 * 256 = 4,096
//     combinations, including +0.0 (0x0000), -0.0 (0x8000), subnormals (scale = 0 and (scale=1, mag=1)),
//     overflow to +/-Inf (scale >= 252 with large magnitudes), and reserved scale 255 -> 0x7FC0 qNaN.
#pragma once
#include "ik_common.h"

// Decode 128 4-bit E2M1 codes (in 0..15) and 128 UE8M0 scales (in 0..255) to bit-exact BF16.
// Used for building the 16-entry E2M1 table once per core and as the exact fallback whenever any
// lane in a 32-column block has a subnormal (s < 2), overflow (s > 252), or NaN (s == 255) scale.
static inline bfloat128 mxfp4_decode_128(ushort128 code16, ushort128 scale16)
{
    const short128 c = *(const short128*)&code16;
    const short128 s = *(const short128*)&scale16;
    const short128 sign = (c & (short)8) << 12;
    const short128 mag = c & (short)7;
    const short128 exp_adj = v_i16_ash_b(mag, (char256)-1) - (short)1;
    const short128 raw_exp = s + exp_adj;
    const short128 mant = v_i16_sel_grt_i16_b(mag, (short)1, (mag & (short)1) << 6, (short128)0);
    short128 body = (raw_exp << 7) | mant;
    // Subnormals: raw_exp == 0 -> 0x40 | (mant >> 1); raw_exp == -1 -> 0x20.
    const short128 sub = v_i16_sel_eq_i16_b(
        raw_exp, (short)0, (short128)0x0040 | v_i16_ash_b(mant, (char256)-1), (short128)0x0020);
    body = v_i16_sel_less_i16_b(raw_exp, (short)1, sub, body);
    // Overflow: raw_exp >= 255 -> 0x7F80 (+/-Inf).
    body = v_i16_sel_geq_i16_b(raw_exp, (short)255, (short128)0x7F80, body);
    // Zero: mag == 0 -> 0 (preserves sign bit for +0.0 / -0.0).
    body = v_i16_sel_eq_i16_b(mag, (short)0, (short128)0, body);
    short128 bf = sign | body;
    // Reserved UE8M0 scale 255 -> canonical quiet NaN 0x7FC0 for all 16 codes (including +/-0.0).
    bf = v_i16_sel_eq_i16_b(s, (short)255, (short128)0x7FC0, bf);
    return *(const bfloat128*)&bf;
}

// Build the 16-entry BF16 E2M1 lookup table (including exact -0.0 = 0x8000 at code 8)
// replicated 8x across all 8 16-lane groups of a bfloat128 (so every dual-group holds
// two identical copies in groups 0 and 1, making v_bf16_shuffle_b invariant to bit 5).
static inline bfloat128 mxfp4_build_e2m1_bf16_lut(void)
{
    const ushort128 lid = read_lane_id_2b_b();
    return mxfp4_decode_128(lid & (unsigned short)15, (ushort128)127);
}

// Undef-income helpers (every read lane is unconditionally written by the instruction,
// avoiding wasted VRF-to-VRF income copies inside the inner loop).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline uchar256 mxfp4_undef_u8(void) { uchar256 u; return u; }
static inline bfloat128 mxfp4_undef_bf16(void) { bfloat128 b; return b; }
#pragma clang diagnostic pop

// Each dual group holds 64 expanded codes with the shuffle enable bit set.
// The index vector repeats each byte twice. BF16 shuffle reads its low byte.
// Duplicate each group, then select its lower and upper 32 codes into the low
// bytes of consecutive 16-bit lanes for the BF16 table shuffle.
static inline uchar256 mxfp4_indices(uchar256 codes, bool upper)
{
    const uchar256 any = mxfp4_undef_u8();
    const uchar256 groups = upper
        ? v_u8_mov_dual_group_all_b(codes, 0xFFFFFFFFu, 2, 2, 3, 3, WRA, any)
        : v_u8_mov_dual_group_all_b(codes, 0xFFFFFFFFu, 0, 0, 1, 1, WRA, any);
    const uchar256 pattern = ((read_lane_id_1b_b() >> 1) & (unsigned char)63) | (unsigned char)0x80;
    return v_u8_shuffle_b(groups, pattern, 0, any);
}

// Scale bytes 0 and 1 can produce subnormals. Shuffle those exact encodings
// from registers so the multiply cannot flush them to zero. Other finite
// scales are exact powers of two. Restore negative zero and canonicalize
// reserved scale 255 after the multiply.
static inline bfloat128 mxfp4_scaled(uchar256 idx, ushort128 scale)
{
    const ushort128 code = read_lane_id_2b_b() & (unsigned short)15;
    const bfloat128 lo = mxfp4_decode_128(code, (ushort128)0);
    const bfloat128 hi = mxfp4_decode_128(code, (ushort128)1);
    const bfloat128 base = v_bf16_shuffle_b(mxfp4_build_e2m1_bf16_lut(), idx, 0, mxfp4_undef_bf16());
    const ushort128 exp = scale << 7;
    const bfloat128 prod = v_bf16_mul_b(base, *(const bfloat128*)&exp);
    const ushort128 bits = v_u16_sel_eq_u16_b(*(const ushort128*)&base, (unsigned short)0x8000,
                                              (ushort128)0x8000, *(const ushort128*)&prod);
    bfloat128 value = v_bf16_shuffle_vb(lo, idx, 0, *(const bfloat128*)&bits, v_u16_cmp_eq_b(scale, 0));
    value = v_bf16_shuffle_vb(hi, idx, 0, value, v_u16_cmp_eq_b(scale, 1));
    const ushort128 out = v_u16_sel_eq_u16_b(scale, (unsigned short)255, (ushort128)0x7FC0, *(const ushort128*)&value);
    return *(const bfloat128*)&out;
}

// Build the 16-entry FP8-143 (minifloat) E2M1 lookup table (including -0.0 = 0x80 at code 8)
// replicated 16x across all 256 lanes. Every E2M1 value (+/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}) is
// represented bit-exactly in Gaudi 2 FP8-143 (bias 7):
//   mag == 0 -> 0x00, mag == 1 -> 0x30 (0.5), mag in 2..7 -> (mag << 2) + 0x30 (1.0..6.0),
//   sign = (code & 8) << 4 (0x80 for codes 8..15).
static inline uchar256 mxfp4_build_e2m1_fp8_lut(void)
{
    const uchar256 lid = read_lane_id_1b_b();
    const uchar256 c = lid & (unsigned char)15;
    const uchar256 sign = (c & (unsigned char)8) << 4;
    const uchar256 mag = c & (unsigned char)7;
    const uchar256 big = (mag << 2) + (unsigned char)0x30;
    const uchar256 nz = v_u8_sel_eq_u8_b(mag, (unsigned char)1, (uchar256)0x30, big);
    const uchar256 body = v_u8_sel_eq_u8_b(mag, (unsigned char)0, (uchar256)0, nz);
    return sign | body;
}

// Decode 256 4-bit E2M1 codes (ub in 0..15) to 256 exact unscaled BF16 values (except -0.0 -> +0.0)
// in 3 VPU instructions: u8 OR + v_u8_shuffle_b (FP8-143 LUT) + v_convert_f8_to_bf16_all_b.
static inline bfloat256 mxfp4_lut_256(uchar256 lut_fp8, uchar256 ub)
{
    const uchar256 idx = ub | (unsigned char)0x80;
    const uchar256 fp8 = v_u8_shuffle_b(lut_fp8, idx, 0, idx);
    return v_convert_f8_to_bf16_all_b(*(const minifloat256*)&fp8, SW_LINEAR);
}

// Clamped squared ReLU: relu(clamp_scale * tanh(x / clamp_scale))^2 in f32 (propagates NaN).
// For x <= 0 (non-NaN), returns +0.0f without evaluating tanh.
static inline float64 mxfp4_clamped_relu2_f32(float64 x, float clamp_scale, float inv_clamp_scale)
{
    const float64 pos = v_f32_max_b(x, 0.0f);
    const float64 c = (float64)clamp_scale * TANH(pos * (float64)inv_clamp_scale);
    const float64 sq = c * c;
    const float64 res = v_f32_sel_grt_f32_b(x, 0.0f, sq, 0.0f);
    // Preserve NaN inputs.
    return v_f32_sel_neq_f32_b(x, x, x, res);
}

// Broadcast 32-bf16 dual group dg (0..3) of a bfloat128 to all 4 dual groups.
#define MXFP4_BCAST_DG_BF16(v_, dg_) ({ \
    const bfloat128 _v = (v_); \
    const int64 _i = v_i32_mov_dual_group_all_b(*(const int64*)&_v, 0xFFFFFFFF, (dg_), (dg_), (dg_), (dg_), WRA, *(const int64*)&_v); \
    *(const uchar256*)&_i; })
