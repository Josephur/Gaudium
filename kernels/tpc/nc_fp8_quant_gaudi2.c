// nc_fp8_quant_gaudi2.c: clean-room Gaudi 2 dynamic per-row BF16 -> FP8-E4M3-143 quantizer
// and single-pass FP8 GEMM output descaler matching Gaudium's nc_wres_read_norm_fp8 /
// nc_wres_write_s FP8-143 (bias 7, max finite +-240.0) and upward power-of-two row-scale
// convention 100% bit-for-bit.
//
// Zero SFU lookups (lookups == 0) -> full 80 KiB Gaudi 2 Large VLM per TPC core.
//
// Builds:
//   -DOP_QUANT (nc_bf16_to_fp8_row_gaudi2.o):
//       x bf16 {K, rows} -> out_fp8 f8_143 {K, rows}, row_scale f32 {64, rows}
//       Index space: 1D {rows}. Scalars: 0.
//       K multiple of 128 (single-HBM-read VLM fast path up to K = 16,384; 2-pass fallback above).
//   -DOP_DESCALE (nc_fp8_descale_bf16_gaudi2.o):
//       raw bf16 {N, rows}, weight_scale bf16 {N}, row_scale_in f32 {64, rows} -> out bf16 {N, rows}
//       Index space: 2D {N / 128, rows}. Scalars: 0.
//       N multiple of 128 with cached channel scales.
#include "ik_common.h"
#include "f8_row.h"

#if defined(OP_QUANT)

#define MAX_QUANT_BLOCKS 128 // up to K = 16,384 (32 KiB VLM << 80 KiB Large VLM)
__local__ bfloat128 ROW_BUF[MAX_QUANT_BLOCKS];

static inline float64 nc_max_reduce64_mag(
    float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    // All lanes of `v` have sign bit 0 (non-negative finite, +Inf = 0x7F800000, or NaN > 0x7F800000),
    // so unsigned u32 max is exact IEEE max and propagates any NaN across all 64 lanes in 6 ops.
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

// Exact upward power-of-two scale s = 2^ceil(log2(max(amax / 240.0, 2^-60))) and exact reciprocal
// inv_s = 1 / s = 2^(-e) via integer exponent subtraction (zero SFU). Clamps s <= 2^126 so
// inv_s >= 2^-126 stays normal in both FP32 and BF16. Propagates NaN.
static inline float128 nc_pow2_fp8_scale(float64 amax)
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

void main(tensor x, tensor out_fp8, tensor row_scale)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int K = get_dim_size(x, 0);
    const int NB = K / 128;
    const int NG = NB / 2;
    const int use_vlm = (NB <= MAX_QUANT_BLOCKS);
    const bfloat128 zero_bf = (bfloat128)0.0bf;
    const ushort128 abs_mask = (ushort128)0x7FFFu;

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        // Pass 1: stream row from HBM, cache in VLM when K <= 16,384, and track unsigned BF16
        // magnitude max (0x0000..0x7F7F finite < 0x7F80 +Inf < 0x7F81..0x7FFF NaN).
        ushort128 umax0 = (ushort128)0u, umax1 = (ushort128)0u;
        int5 xc = {0, t, 0, 0, 0};
        if (use_vlm) {
            int b = 0;
#pragma unroll 4
            for (; b + 2 <= NB; b += 2) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
                const bfloat128 v1 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
                ROW_BUF[b] = v0;
                ROW_BUF[b + 1] = v1;
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&v0) & abs_mask);
                umax1 = v_u16_max_b(umax1, (*(const ushort128*)&v1) & abs_mask);
            }
            if (b < NB) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS);
                ROW_BUF[b] = v0;
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&v0) & abs_mask);
            }
        } else {
            int b = 0;
#pragma unroll 4
            for (; b + 2 <= NB; b += 2) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(xc, x); xc[0] += 128;
                const bfloat128 v1 = v_bf16_ld_tnsr_b(xc, x); xc[0] += 128;
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&v0) & abs_mask);
                umax1 = v_u16_max_b(umax1, (*(const ushort128*)&v1) & abs_mask);
            }
            if (b < NB) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(xc, x);
                umax0 = v_u16_max_b(umax0, (*(const ushort128*)&v0) & abs_mask);
            }
        }

        const ushort128 umax_b = v_u16_max_b(umax0, umax1);
        const float128 af = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&umax_b);
        const uint64 u_pair = v_u32_max_b(*(const uint64*)&af.v1, *(const uint64*)&af.v2);
        const float64 amax = nc_max_reduce64_mag(*(const float64*)&u_pair, P8, P4, P2, P1);
        const float128 sc = nc_pow2_fp8_scale(amax);
        const float64 sx = sc.v1, inv_sx = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), row_scale, sx);

        // inv_sx is an exact power of two in [2^-126, 2^60] (or NaN), so BF16 holds it with
        // 0 bits of rounding error. On Gaudi 2 TPC both mul.bf16 and mul.f32 execute
        // FMA(a, b, +0.0) in RNE with FTZ, so v_bf16_mul_b is 100% bit-identical to the f32
        // scale path of nc_wres_read_norm_fp8 while cutting Pass 2 VPU instructions by 3x.
        float128 inv_pair;
        inv_pair.v1 = inv_sx;
        inv_pair.v2 = inv_sx;
        const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b(inv_pair, SW_RHNE);

        // Pass 2: scale by exact power-of-two inv_bf and store fp8_143 (256 channels/store).
        int5 oc = {0, t, 0, 0, 0};
        if (use_vlm) {
            int g = 0;
#pragma unroll 4
            for (; g + 2 <= NG; g += 2) {
                const bfloat128 lo0 = v_bf16_mul_b(ROW_BUF[2 * g], inv_bf);
                const bfloat128 hi0 = v_bf16_mul_b(ROW_BUF[2 * g + 1], inv_bf);
                const bfloat128 lo1 = v_bf16_mul_b(ROW_BUF[2 * g + 2], inv_bf);
                const bfloat128 hi1 = v_bf16_mul_b(ROW_BUF[2 * g + 3], inv_bf);
                F8_ROW(oc, out_fp8, lo0, hi0); oc[0] += 256;
                F8_ROW(oc, out_fp8, lo1, hi1); oc[0] += 256;
            }
            if (g < NG) {
                const bfloat128 lo0 = v_bf16_mul_b(ROW_BUF[2 * g], inv_bf);
                const bfloat128 hi0 = v_bf16_mul_b(ROW_BUF[2 * g + 1], inv_bf);
                F8_ROW(oc, out_fp8, lo0, hi0); oc[0] += 256;
            }
            if (NB & 1) {
                // Odd multiple of 128: hardware AGU clips lanes 128..255 at dim0 == K.
                const bfloat128 lo = v_bf16_mul_b(ROW_BUF[2 * NG], inv_bf);
                F8_ROW(oc, out_fp8, lo, zero_bf);
            }
        } else {
            int5 rc = {0, t, 0, 0, 0};
#pragma unroll 4
            for (int g = 0; g < NG; ++g) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(rc, x, SW_L0CS); rc[0] += 128;
                const bfloat128 v1 = v_bf16_ld_tnsr_b(rc, x, SW_L0CS); rc[0] += 128;
                const bfloat128 lo = v_bf16_mul_b(v0, inv_bf);
                const bfloat128 hi = v_bf16_mul_b(v1, inv_bf);
                F8_ROW(oc, out_fp8, lo, hi); oc[0] += 256;
            }
            if (NB & 1) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(rc, x, SW_L0CS);
                const bfloat128 lo = v_bf16_mul_b(v0, inv_bf);
                F8_ROW(oc, out_fp8, lo, zero_bf);
            }
        }
    }
}

#elif defined(OP_DESCALE)

static inline void descale(tensor raw, tensor weight_scale, tensor out, float64 sa, int t, int b)
{
    const int5 rc = {128 * b, t, 0, 0, 0};
    const int5 wc = {128 * b, 0, 0, 0, 0};
    const float128 ur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, raw, SW_L0CS));
    const float128 sw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, weight_scale));
    const float128 y = MUL2(MUL2(ur, sw.v1, sw.v2), sa, sa);
    v_bf16_st_tnsr(rc, out, v_convert_f32_to_bf16_all_b(y, SW_RHNE));
}

void main(tensor raw, tensor weight_scale, tensor row_scale_in, tensor out)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    // Read the repeated channel scales through the normal cache path.
    // Keep streaming GEMM output separate and overlap independent vectors.
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        const float64 sa = (float64)s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, row_scale_in));
        const int end = off[0] + sz[0];
        int b = off[0];
        const int full = end - (sz[0] & 7);
        for (; b < full; b += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                descale(raw, weight_scale, out, sa, t, b + j);
        }
        if (sz[0] & 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                descale(raw, weight_scale, out, sa, t, b + j);
            b += 4;
        }
        for (; b < end; ++b)
            descale(raw, weight_scale, out, sa, t, b);
    }
}

#else
#error "Define OP_QUANT or OP_DESCALE"
#endif
