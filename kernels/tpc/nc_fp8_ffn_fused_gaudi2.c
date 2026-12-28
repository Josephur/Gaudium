// nc_fp8_ffn_fused_gaudi2.c: clean-room zero-SFU fused FP8 FFN activation kernel
// (`descale + clamped ReLU^2 + dynamic per-row FP8-143 quantization`) for Dense MLP
// (`w1 -> w2`) and Shared Experts (`shared_w1 -> shared_w2`).
//
// Replaces SFU RECIP (v_reciprocal_f32) with pure-VPU Newton-Raphson ik_recip so SFU LUT
// lookups == 0, unlocking Gaudi 2's 80 KiB Large VLM (MAX_A_BLOCKS = 256 -> 64 KiB VLM ->
// single-pass HBM read up to N = 32,768, covering Nano Shared 4096, Flash Shared 7168,
// Nano Dense 12288, and Flash Dense 22528 without the 2-pass HBM re-read + recompute spill
// of 16 KiB Small-VLM nc_relu2_fp8).
//
// Build (1D index space {T}, 5 tensors, 1 scalar):
//   nc_fp8_descale_relu2_fp8_gaudi2.o:
//       x_raw bf16 {N, T}, s_w1 bf16 {N}, s_x f32 {64, T}
//       -> out_fp8 f8_143 {N, T}, act_scale f32 {64, T}
//       Scalar: clamp_bits (f32). Constraint: N > 0, N % 256 == 0.
#include "ik_common.h"
#include "f8_row.h"

#define MAX_A_BLOCKS 256 // up to N = 32,768 (64 KiB VLM << 80 KiB Gaudi 2 Large VLM, 0 SFU LUTs)
__local__ bfloat128 ACT_BUF[MAX_A_BLOCKS];

static inline float64 ffn_max_reduce64_mag(
    float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    uint64 u = *(const uint64*)&v;
    float64 f = *(const float64*)&u;
    float64 sh;
    sh = v_f32_shuffle_b(f, P8, 0, f); u = v_u32_max_b(u, *(const uint64*)&sh); f = *(const float64*)&u;
    sh = v_f32_shuffle_b(f, P4, 0, f); u = v_u32_max_b(u, *(const uint64*)&sh); f = *(const float64*)&u;
    sh = v_f32_shuffle_b(f, P2, 0, f); u = v_u32_max_b(u, *(const uint64*)&sh); f = *(const float64*)&u;
    sh = v_f32_shuffle_b(f, P1, 0, f); u = v_u32_max_b(u, *(const uint64*)&sh); f = *(const float64*)&u;
    sh = v_f32_mov_dual_group_all_b(f, 0xFFFFFFFF, 1, 0, 3, 2, WRA, f); u = v_u32_max_b(u, *(const uint64*)&sh); f = *(const float64*)&u;
    sh = v_f32_mov_dual_group_all_b(f, 0xFFFFFFFF, 2, 3, 0, 1, WRA, f); u = v_u32_max_b(u, *(const uint64*)&sh);
    return *(const float64*)&u;
}

static inline float128 ffn_pow2_fp8_scale(float64 amax)
{
    const float64 floor_s = (float64)8.673617379884035e-19f; // 2^-60
    const float64 ceil_s = (float64)8.507059173023462e37f;   // 2^126
    float64 q = v_f32_max_b(amax * (float64)(1.0f / 240.0f), floor_s);
    q = v_f32_min_b(q, ceil_s);
    const uint64 uq = *(const uint64*)&q;
    const uint64 us = (uq + (uint64)0x007FFFFFu) & (uint64)0x7F800000u;
    const uint64 uinv = (uint64)0x7F000000u - us;
    const float64 s_fin = *(const float64*)&us;
    const float64 inv_fin = *(const float64*)&uinv;
    float128 res;
    res.v1 = v_f32_sel_neq_f32_b(amax, amax, amax, s_fin);
    res.v2 = v_f32_sel_neq_f32_b(amax, amax, amax, inv_fin);
    return res;
}

// Zero-SFU clamped squared-ReLU: relu(clamp_scale * tanh(x / clamp_scale))^2 in f32.
// Uses pure-VPU ik_recip on (t + 1.0) in [1.0, 2.0] (<= 1.6e-9 error, 0 SFU LUTs).
static inline float64 clamped_relu2_nosfu(float64 x, float clamp_scale, float inv_clamp_scale)
{
    const float64 pos = v_f32_max_b(x, 0.0f);
    const float64 a = pos * (float64)inv_clamp_scale;
    const float64 t = EXPD(a * -2.0f);
    const float64 big = ((float64)1.0f - t) * ik_recip(t + (float64)1.0f);
    const float64 a2 = a * a;
    const float64 small = a * ((a2 * 0.13333333333f - 0.33333333333f) * a2 + 1.0f);
    const float64 m = v_f32_sel_less_f32_b(a, 0.015625f, small, big);
    const float64 c = (float64)clamp_scale * m;
    const float64 sq = c * c;
    const float64 res = v_f32_sel_grt_f32_b(x, 0.0f, sq, 0.0f);
    return v_f32_sel_neq_f32_b(x, x, x, res);
}

void main(tensor x_raw, tensor s_w1, tensor s_x, tensor out_fp8, tensor act_scale, int clamp_bits)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int N = get_dim_size(x_raw, 0);
    if (N <= 0 || (N & 255) != 0) return;
    const int NB = N / 128;
    const int NG = N / 256;
    const float clamp_scale = *(const float*)&clamp_bits;
    const float inv_clamp_scale = 1.0f / clamp_scale;
    const int use_vlm = (NB <= MAX_A_BLOCKS);
    const ushort128 abs_mask = (ushort128)0x7FFFu;

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        const float64 sx = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_x);
        ushort128 umax0 = (ushort128)0u, umax1 = (ushort128)0u;
        int5 xc = {0, t, 0, 0, 0};
        int5 wc = {0, 0, 0, 0, 0};

        if (use_vlm) {
            for (int b = 0; b < NB; b += 2) {
                const float128 xr0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS)); xc[0] += 128;
                const float128 sw0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(wc, s_w1)); wc[0] += 128;
                const float128 xf0 = MUL2(MUL2(xr0, sw0.v1, sw0.v2), sx, sx);
                float128 yf0;
                yf0.v1 = clamped_relu2_nosfu(xf0.v1, clamp_scale, inv_clamp_scale);
                yf0.v2 = clamped_relu2_nosfu(xf0.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(yf0, SW_RHNE);
                ACT_BUF[b] = yb0;
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&yb0) & abs_mask);

                const float128 xr1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(xc, x_raw, SW_L0CS)); xc[0] += 128;
                const float128 sw1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(wc, s_w1)); wc[0] += 128;
                const float128 xf1 = MUL2(MUL2(xr1, sw1.v1, sw1.v2), sx, sx);
                float128 yf1;
                yf1.v1 = clamped_relu2_nosfu(xf1.v1, clamp_scale, inv_clamp_scale);
                yf1.v2 = clamped_relu2_nosfu(xf1.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(yf1, SW_RHNE);
                ACT_BUF[b + 1] = yb1;
                umax1 = v_u16_max_b(umax1, (*(const ushort128*)&yb1) & abs_mask);
            }
        } else {
            for (int b = 0; b < NB; b += 2) {
                const float128 xr0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(xc, x_raw)); xc[0] += 128;
                const float128 sw0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(wc, s_w1)); wc[0] += 128;
                const float128 xf0 = MUL2(MUL2(xr0, sw0.v1, sw0.v2), sx, sx);
                float128 yf0;
                yf0.v1 = clamped_relu2_nosfu(xf0.v1, clamp_scale, inv_clamp_scale);
                yf0.v2 = clamped_relu2_nosfu(xf0.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(yf0, SW_RHNE);
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&yb0) & abs_mask);

                const float128 xr1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(xc, x_raw)); xc[0] += 128;
                const float128 sw1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(wc, s_w1)); wc[0] += 128;
                const float128 xf1 = MUL2(MUL2(xr1, sw1.v1, sw1.v2), sx, sx);
                float128 yf1;
                yf1.v1 = clamped_relu2_nosfu(xf1.v1, clamp_scale, inv_clamp_scale);
                yf1.v2 = clamped_relu2_nosfu(xf1.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(yf1, SW_RHNE);
                umax1 = v_u16_max_b(umax1, (*(const ushort128*)&yb1) & abs_mask);
            }
        }

        const ushort128 umax_b = v_u16_max_b(umax0, umax1);
        const float128 af = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&umax_b);
        const uint64 u_pair = v_u32_max_b(*(const uint64*)&af.v1, *(const uint64*)&af.v2);
        const float64 amax = ffn_max_reduce64_mag(*(const float64*)&u_pair, P8, P4, P2, P1);
        const float128 sc = ffn_pow2_fp8_scale(amax);
        const float64 sa = sc.v1, inv_sa = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sa);

        float128 inv_pair;
        inv_pair.v1 = inv_sa;
        inv_pair.v2 = inv_sa;
        const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b(inv_pair, SW_RHNE);

        int5 oc = {0, t, 0, 0, 0};
        if (use_vlm) {
            int g = 0;
            for (; g + 2 <= NG; g += 2) {
                const bfloat128 lo0 = v_bf16_mul_b(ACT_BUF[2 * g], inv_bf);
                const bfloat128 hi0 = v_bf16_mul_b(ACT_BUF[2 * g + 1], inv_bf);
                const bfloat128 lo1 = v_bf16_mul_b(ACT_BUF[2 * g + 2], inv_bf);
                const bfloat128 hi1 = v_bf16_mul_b(ACT_BUF[2 * g + 3], inv_bf);
                F8_ROW(oc, out_fp8, lo0, hi0); oc[0] += 256;
                F8_ROW(oc, out_fp8, lo1, hi1); oc[0] += 256;
            }
            if (g < NG) {
                const bfloat128 lo0 = v_bf16_mul_b(ACT_BUF[2 * g], inv_bf);
                const bfloat128 hi0 = v_bf16_mul_b(ACT_BUF[2 * g + 1], inv_bf);
                F8_ROW(oc, out_fp8, lo0, hi0);
            }
        } else {
            int5 rc = {0, t, 0, 0, 0};
            int5 swc = {0, 0, 0, 0, 0};
            for (int g = 0; g < NG; ++g) {
                const float128 xr0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(rc, x_raw, SW_L0CS)); rc[0] += 128;
                const float128 sw0 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(swc, s_w1)); swc[0] += 128;
                const float128 xf0 = MUL2(MUL2(xr0, sw0.v1, sw0.v2), sx, sx);
                float128 yf0;
                yf0.v1 = clamped_relu2_nosfu(xf0.v1, clamp_scale, inv_clamp_scale);
                yf0.v2 = clamped_relu2_nosfu(xf0.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 lo = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(yf0, SW_RHNE), inv_bf);

                const float128 xr1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(rc, x_raw, SW_L0CS)); rc[0] += 128;
                const float128 sw1 = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(swc, s_w1)); swc[0] += 128;
                const float128 xf1 = MUL2(MUL2(xr1, sw1.v1, sw1.v2), sx, sx);
                float128 yf1;
                yf1.v1 = clamped_relu2_nosfu(xf1.v1, clamp_scale, inv_clamp_scale);
                yf1.v2 = clamped_relu2_nosfu(xf1.v2, clamp_scale, inv_clamp_scale);
                const bfloat128 hi = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(yf1, SW_RHNE), inv_bf);

                F8_ROW(oc, out_fp8, lo, hi); oc[0] += 256;
            }
        }
    }
}
