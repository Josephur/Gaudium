// nc_wres_fused_gaudi2.c: fused wide-residual write + next read(s) + RMSNorm(s) in a single
// pass over the S residual streams (S = 3, any S <= 8; H multiple of 128, up to 8192).
//
// Eliminates 1 to 2 full HBM passes over streams {H, S, T} and 1 to 2 TPC launches per sublayer
// boundary while staying bit-for-bit identical to nc_wres_write[2] + nc_wres_read_norm (x1 or x2).
// Zero SFU LUTs (pure VPU Cody-Waite EXPD + Newton-Raphson ik_recip / ik_rsqrt), so 32 KiB VLM
// safely fits in Gaudi 2's 80 KiB Large VLM.
//
// Builds (all 1D index space {T}):
//   -DREAD1                      (nc_wres_wr_rn):             write(1 upd) + 1 BF16 read_norm       (8 tensors, 2 scalars)
//   -DREAD2                      (nc_wres_wr_rn2):            write(1 upd) + 2 BF16 read_norms      (11 tensors, 2 scalars)
//   -DEXTRA -DREAD1              (nc_wres_wr2_rn):            write2(2 upd) + 1 BF16 read_norm      (9 tensors, 2 scalars)
//   -DEXTRA -DREAD2              (nc_wres_wr2_rn2):           write2(2 upd) + 2 BF16 read_norms     (12 tensors, 2 scalars)
//   -DREAD2_ONLY                 (nc_wres_read2_norm):        2 BF16 read_norms from 1 pass         (7 tensors, 1 scalar)
//   -DREAD1_FP8                  (nc_wres_wr_rn_fp8):         write(1 upd) + 1 FP8-143 read_norm    (9 tensors, 2 scalars)
//   -DEXTRA_SCALED -DREAD1       (nc_wres_wr2_scaled_rn):     write2_s + 1 BF16 read_norm           (11 tensors, 2 scalars)
//   -DEXTRA_SCALED -DREAD2       (nc_wres_wr2_scaled_rn2):    write2_s + 2 BF16 read_norms          (14 tensors, 2 scalars)
//   -DEXTRA_SCALED -DREAD1_FP8   (nc_wres_wr2_scaled_rn_fp8): write2_s + 1 FP8-143 read_norm        (12 tensors, 2 scalars)
//   -DREAD1_ONLY -DDUAL1         (nc_wres_read_norm_dual):    1 dual BF16+FP8 read_norm             (6 tensors, 1 scalar)
//   -DREAD2_ONLY -DDUAL1         (nc_wres_read2_norm_dual):   dual BF16+FP8 read1 + BF16 read2      (9 tensors, 1 scalar)
//   -DREAD1 -DDUAL1              (nc_wres_wr_rn_dual):        write + 1 dual BF16+FP8 read_norm     (10 tensors, 2 scalars)
//   -DREAD2 -DDUAL1              (nc_wres_wr_rn2_dual):       write + dual read1 + BF16 read2       (13 tensors, 2 scalars)
//   -DEXTRA_SCALED -DREAD1 -DDUAL1 (nc_wres_wr2_scaled_rn_dual):  write2_s + dual read1             (13 tensors, 2 scalars)
//   -DEXTRA_SCALED -DREAD2 -DDUAL1 (nc_wres_wr2_scaled_rn2_dual): write2_s + dual read1 + BF16 r2   (16 tensors, 2 scalars)
//   -DSCALED_UPD -DREAD1           (nc_wres_wrs_rn):              write_s(1 upd) + 1 BF16 read_norm (10 tensors, 2 scalars)
//   -DSCALED_UPD -DREAD2           (nc_wres_wrs_rn2):             write_s(1 upd) + 2 BF16 read_norm (13 tensors, 2 scalars)
//   -DSCALED_UPD -DREAD1_FP8       (nc_wres_wrs_rn_fp8):          write_s(1 upd) + 1 FP8 read_norm  (11 tensors, 2 scalars)
//   -DSCALED_UPD -DREAD1 -DDUAL1   (nc_wres_wrs_rn_dual):         write_s(1 upd) + dual read1       (12 tensors, 2 scalars)
//   -DSCALED_UPD -DREAD2 -DDUAL1   (nc_wres_wrs_rn2_dual):        write_s(1 upd) + dual r1 + BF16 r2(15 tensors, 2 scalars)
#include "ik_common.h"
#if defined(READ1_FP8) || defined(DUAL1)
#include "f8_row.h"
#endif

#define MAX_STREAMS 8
#define MAX_BLOCKS 64   // up to H = 8192 (Nano 24, Flash 44)

__local__ bfloat128 MIX1[MAX_BLOCKS];
#if defined(READ2) || defined(READ2_ONLY)
__local__ bfloat128 MIX2[MAX_BLOCKS];
#endif

// All streams fit in the first dual group. Evaluate each logit vector
// once and replicate it before selecting individual stream coefficients.
static inline float64 gates(float64 v)
{
    const float64 e = EXPD(-v_f32_abs_b(v));
    const float64 r = ik_recip(1.0f + e);
    const float64 g = v_f32_sel_less_f32_b(v, 0.0f, e * r, r);
    return MOVDG_ALL(g, 0, 0, 0, 0, g);
}

#define LOGITS(x) v_f32_ld_tnsr_partial_b((int5){0}, x, S - 1, 0)
#define FACTOR(x, i) v_f32_shuffle_b(x, (uchar256)(128 + (i)), 0, x)

// Keep the common three-stream mix in registers. Preserve stream
// order, including the BF16 write/read boundary before each read MAC.
#define MIX_ALL_STREAMS \
    if (S == 3) { \
        MIX_STREAM(0) MIX_STREAM(1) MIX_STREAM(2) \
    } else { \
        for (int i = 0; i < S; ++i) { MIX_STREAM(i) } \
    }

// One stream's gate, for the scaled, FP8 and dual builds that load their logits one by one.
static inline float64 vec_sigmoid_scalar(float x)
{
    const float64 v = (float64)x;
    const float64 ax = v_f32_abs_b(v);
    const float64 e = EXPD(-ax);
    const float64 r = ik_recip(1.0f + e);
    return v_f32_sel_less_f32_b(v, 0.0f, e * r, r);
}

#ifndef SCALED_UPD
#ifndef DUAL1
#if defined(READ1_FP8) || defined(EXTRA_SCALED)

#ifdef READ1_FP8
// Exact max-reduction order and upward power-of-two FP8-143 scale matching nc_fp8_gaudi2.c (0 SFU).
static inline float64 max_reduce64_fp8(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P8, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P1, 0, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, v));
    return v;
}

static inline float128 pow2_fp8_scale(float64 amax)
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
#endif

#if defined(EXTRA_SCALED) && defined(READ2)
void main(tensor streams_in, tensor update, tensor extra_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2,
          int max_forget_bits, int eps_bits)
#elif defined(EXTRA_SCALED) && defined(READ1_FP8)
void main(tensor streams_in, tensor update, tensor extra_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(EXTRA_SCALED)
void main(tensor streams_in, tensor update, tensor extra_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1,
          int max_forget_bits, int eps_bits)
#else
void main(tensor streams_in, tensor update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams_in, 0);
    const int S = get_dim_size(streams_in, 1);
    const int NB = H / 128;
    if (S > MAX_STREAMS || NB > MAX_BLOCKS) return;
#ifdef READ1_FP8
    if ((H & 255) != 0) return;
    const int NG = H / 256;
#endif
    const float max_forget = *(const float*)&max_forget_bits;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    float64 w_fac[MAX_STREAMS], r_fac[MAX_STREAMS], f1[MAX_STREAMS];
#ifdef READ2
    float64 f2[MAX_STREAMS];
#endif
    for (int s = 0; s < S; ++s) {
        const float wl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), write_logit));
        const float rl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), retention_logit));
        w_fac[s] = (float64)2.0f * vec_sigmoid_scalar(wl);
        r_fac[s] = (float64)1.0f - (float64)max_forget * vec_sigmoid_scalar(-rl);
        f1[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read1_logit)));
#ifdef READ2
        f2[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read2_logit)));
#endif
    }

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
#ifdef EXTRA_SCALED
        const float64 sa = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_a);
#endif
        float128 a1 = {0.0f, 0.0f};
#ifdef READ2
        float128 a2 = {0.0f, 0.0f};
#endif
        for (int b = 0; b < NB; ++b) {
            const int5 uc = {128 * b, t, 0, 0, 0};
#ifdef EXTRA_SCALED
            const float128 sw = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s_w));
            const float128 u_rt = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
            const float128 ex_r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_raw));
            const float128 u = MAC2(MUL2(ex_r, sw.v1, sw.v2), sa, sa, u_rt);
#else
            const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
#endif
            float128 m1 = {0.0f, 0.0f};
#ifdef READ2
            float128 m2 = {0.0f, 0.0f};
#endif
            for (int s = 0; s < S; ++s) {
                const int5 sc = {128 * b, s, t, 0, 0};
                const float128 xs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, streams_in));
                const float128 ns = MAC2(u, w_fac[s], w_fac[s], MUL2(xs, r_fac[s], r_fac[s]));
                const bfloat128 nsb = v_convert_f32_to_bf16_all_b(ns, SW_RHNE);
                v_bf16_st_tnsr(sc, streams_out, nsb);
                // Convert back from BF16 in register to match unfused write -> read_norm bit-for-bit.
                const float128 nsf = v_convert_bf16_to_f32_all_b(nsb);
                m1 = MAC2(nsf, f1[s], f1[s], m1);
#ifdef READ2
                m2 = MAC2(nsf, f2[s], f2[s], m2);
#endif
            }
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b(m1, SW_RHNE);
            MIX1[b] = mb1;
            const float128 xf1 = v_convert_bf16_to_f32_all_b(mb1);
            a1 = MAC2(xf1, xf1.v1, xf1.v2, a1);
#ifdef READ2
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b(m2, SW_RHNE);
            MIX2[b] = mb2;
            const float128 xf2 = v_convert_bf16_to_f32_all_b(mb2);
            a2 = MAC2(xf2, xf2.v1, xf2.v2, a2);
#endif
        }
        const float64 irms1 = ik_rsqrt(REDUCE64(a1.v1 + a1.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#ifdef READ1_FP8
        float64 amax = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const float128 xf1 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1 = MUL2(MUL2(xf1, irms1, irms1), wf1.v1, wf1.v2);
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y1, SW_RHNE);
            MIX1[b] = yb;
            const float128 yf = v_convert_bf16_to_f32_all_b(yb);
            amax = v_f32_max_b(amax, v_f32_abs_b(yf.v1));
            amax = v_f32_max_b(amax, v_f32_abs_b(yf.v2));
            amax = v_f32_sel_neq_f32_b(yf.v1, yf.v1, yf.v1, amax);
            amax = v_f32_sel_neq_f32_b(yf.v2, yf.v2, yf.v2, amax);
        }
        amax = max_reduce64_fp8(amax, P8, P4, P2, P1);
        const float128 sc = pow2_fp8_scale(amax);
        const float64 sx = sc.v1, inv_sx = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sx);
        for (int g = 0; g < NG; ++g) {
            const float128 f0 = v_convert_bf16_to_f32_all_b(MIX1[2 * g]);
            const float128 f1v = v_convert_bf16_to_f32_all_b(MIX1[2 * g + 1]);
            const float128 s0 = MUL2(f0, inv_sx, inv_sx);
            const float128 s1 = MUL2(f1v, inv_sx, inv_sx);
            const bfloat128 lo = v_convert_f32_to_bf16_all_b(s0, SW_RHNE);
            const bfloat128 hi = v_convert_f32_to_bf16_all_b(s1, SW_RHNE);
            F8_ROW(((int5){256 * g, t, 0, 0, 0}), out1_fp8, lo, hi);
        }
#else
#ifdef READ2
        const float64 irms2 = ik_rsqrt(REDUCE64(a2.v1 + a2.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#endif
        for (int b = 0; b < NB; ++b) {
            const float128 xf1 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1 = MUL2(MUL2(xf1, irms1, irms1), wf1.v1, wf1.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, v_convert_f32_to_bf16_all_b(y1, SW_RHNE));
#ifdef READ2
            const float128 xf2 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2 = MUL2(MUL2(xf2, irms2, irms2), wf2.v1, wf2.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2, SW_RHNE));
#endif
        }
#endif
    }
}

#elif defined(READ2_ONLY)
void main(tensor streams, tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor out1, tensor out2, int eps_bits)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams, 0);
    const int S = get_dim_size(streams, 1);
    const int NB = H / 128;
    if (S <= 0 || S > MAX_STREAMS || NB > MAX_BLOCKS) return;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    const float64 f1 = gates(LOGITS(read1_logit));
    const float64 f2 = gates(LOGITS(read2_logit));

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        float128 a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f};
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            float128 m1 = {0.0f, 0.0f}, m2 = {0.0f, 0.0f};
#define MIX_STREAM(s) { \
    const float128 xs = v_convert_bf16_to_f32_all_b( \
        v_bf16_ld_tnsr_b(((int5){128 * b, s, t, 0, 0}), streams)); \
    m1 = MAC2(xs, FACTOR(f1, s), FACTOR(f1, s), m1); \
    m2 = MAC2(xs, FACTOR(f2, s), FACTOR(f2, s), m2); \
}
            MIX_ALL_STREAMS
#undef MIX_STREAM
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b(m1, SW_RHNE);
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b(m2, SW_RHNE);
            MIX1[b] = mb1;
            MIX2[b] = mb2;
            const float128 xf1 = v_convert_bf16_to_f32_all_b(mb1);
            const float128 xf2 = v_convert_bf16_to_f32_all_b(mb2);
            a1 = MAC2(xf1, xf1.v1, xf1.v2, a1);
            a2 = MAC2(xf2, xf2.v1, xf2.v2, a2);
        }
        const float64 irms1 = ik_rsqrt(REDUCE64(a1.v1 + a1.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
        const float64 irms2 = ik_rsqrt(REDUCE64(a2.v1 + a2.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 xf1 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1 = MUL2(MUL2(xf1, irms1, irms1), wf1.v1, wf1.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, v_convert_f32_to_bf16_all_b(y1, SW_RHNE));

            const float128 xf2 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2 = MUL2(MUL2(xf2, irms2, irms2), wf2.v1, wf2.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2, SW_RHNE));
        }
    }
}
#else

#if defined(EXTRA) && defined(READ2)
void main(tensor streams_in, tensor update, tensor extra_update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2,
          int max_forget_bits, int eps_bits)
#elif defined(EXTRA) && defined(READ1)
void main(tensor streams_in, tensor update, tensor extra_update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1,
          int max_forget_bits, int eps_bits)
#elif defined(READ2)
void main(tensor streams_in, tensor update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2,
          int max_forget_bits, int eps_bits)
#else
void main(tensor streams_in, tensor update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1,
          int max_forget_bits, int eps_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams_in, 0);
    const int S = get_dim_size(streams_in, 1);
    const int NB = H / 128;
    if (S <= 0 || S > MAX_STREAMS || NB > MAX_BLOCKS) return;
    const float max_forget = *(const float*)&max_forget_bits;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    const float64 w_fac = (float64)2.0f * gates(LOGITS(write_logit));
    const float64 r_fac = (float64)1.0f - (float64)max_forget * gates(-LOGITS(retention_logit));
    const float64 f1 = gates(LOGITS(read1_logit));
#ifdef READ2
    const float64 f2 = gates(LOGITS(read2_logit));
#endif

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        float128 a1 = {0.0f, 0.0f};
#ifdef READ2
        float128 a2 = {0.0f, 0.0f};
#endif
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const int5 uc = {128 * b, t, 0, 0, 0};
            float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
#ifdef EXTRA
            const float128 ex = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_update));
            u = ADD2(u, ex.v1, ex.v2);
#endif
            float128 m1 = {0.0f, 0.0f};
#ifdef READ2
            float128 m2 = {0.0f, 0.0f};
#endif
#ifdef READ2
#define READ_SECOND(v, s) m2 = MAC2(v, FACTOR(f2, s), FACTOR(f2, s), m2)
#else
#define READ_SECOND(v, s)
#endif
#define MIX_STREAM(s) { \
    const int5 sc = {128 * b, s, t, 0, 0}; \
    const float128 xs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, streams_in)); \
    const float128 ns = MAC2(u, FACTOR(w_fac, s), FACTOR(w_fac, s), MUL2(xs, FACTOR(r_fac, s), FACTOR(r_fac, s))); \
    const bfloat128 nsb = v_convert_f32_to_bf16_all_b(ns, SW_RHNE); \
    v_bf16_st_tnsr(sc, streams_out, nsb); \
    const float128 nsf = v_convert_bf16_to_f32_all_b(nsb); \
    m1 = MAC2(nsf, FACTOR(f1, s), FACTOR(f1, s), m1); \
    READ_SECOND(nsf, s); \
}
            MIX_ALL_STREAMS
#undef MIX_STREAM
#undef READ_SECOND
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b(m1, SW_RHNE);
            MIX1[b] = mb1;
            const float128 xf1 = v_convert_bf16_to_f32_all_b(mb1);
            a1 = MAC2(xf1, xf1.v1, xf1.v2, a1);
#ifdef READ2
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b(m2, SW_RHNE);
            MIX2[b] = mb2;
            const float128 xf2 = v_convert_bf16_to_f32_all_b(mb2);
            a2 = MAC2(xf2, xf2.v1, xf2.v2, a2);
#endif
        }
        const float64 irms1 = ik_rsqrt(REDUCE64(a1.v1 + a1.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#ifdef READ2
        const float64 irms2 = ik_rsqrt(REDUCE64(a2.v1 + a2.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#endif
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 xf1 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1 = MUL2(MUL2(xf1, irms1, irms1), wf1.v1, wf1.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, v_convert_f32_to_bf16_all_b(y1, SW_RHNE));
#ifdef READ2
            const float128 xf2 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2 = MUL2(MUL2(xf2, irms2, irms2), wf2.v1, wf2.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2, SW_RHNE));
#endif
        }
    }
}
#endif
#else

static inline float64 dual_max_reduce64_mag(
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

static inline float128 dual_pow2_fp8_scale(float64 amax)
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

#if defined(READ1_ONLY)
void main(tensor streams_in, tensor read1_logit, tensor norm1_w,
          tensor out1, tensor out1_fp8, tensor act_scale, int eps_bits)
#elif defined(READ2_ONLY)
void main(tensor streams_in, tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor out1, tensor out2, tensor out1_fp8, tensor act_scale, int eps_bits)
#elif defined(EXTRA_SCALED) && defined(READ2)
void main(tensor streams_in, tensor update, tensor extra_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(EXTRA_SCALED)
void main(tensor streams_in, tensor update, tensor extra_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(READ2)
void main(tensor streams_in, tensor update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#else
void main(tensor streams_in, tensor update,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams_in, 0);
    const int S = get_dim_size(streams_in, 1);
    const int NB = H / 128;
    if (S > MAX_STREAMS || NB > MAX_BLOCKS || (H & 255) != 0) return;
    const int NG = H / 256;
#if !defined(READ1_ONLY) && !defined(READ2_ONLY)
    const float max_forget = *(const float*)&max_forget_bits;
#endif
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;
    const ushort128 abs_mask = (ushort128)0x7FFFu;

#if !defined(READ1_ONLY) && !defined(READ2_ONLY)
    float64 w_fac[MAX_STREAMS], r_fac[MAX_STREAMS];
#endif
    float64 f1[MAX_STREAMS];
#if defined(READ2) || defined(READ2_ONLY)
    float64 f2[MAX_STREAMS];
#endif
    for (int s = 0; s < S; ++s) {
#if !defined(READ1_ONLY) && !defined(READ2_ONLY)
        const float wl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), write_logit));
        const float rl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), retention_logit));
        w_fac[s] = (float64)2.0f * vec_sigmoid_scalar(wl);
        r_fac[s] = (float64)1.0f - (float64)max_forget * vec_sigmoid_scalar(-rl);
#endif
        f1[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read1_logit)));
#if defined(READ2) || defined(READ2_ONLY)
        f2[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read2_logit)));
#endif
    }

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
#ifdef EXTRA_SCALED
        const float64 sa = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_a);
#endif
        float128 a1 = {0.0f, 0.0f};
#if defined(READ2) || defined(READ2_ONLY)
        float128 a2 = {0.0f, 0.0f};
#endif
        for (int b = 0; b < NB; ++b) {
#if !defined(READ1_ONLY) && !defined(READ2_ONLY)
            const int5 uc = {128 * b, t, 0, 0, 0};
#ifdef EXTRA_SCALED
            const float128 sw = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s_w));
            const float128 u_rt = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
            const float128 ex_r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_raw));
            const float128 u = MAC2(MUL2(ex_r, sw.v1, sw.v2), sa, sa, u_rt);
#else
            const float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
#endif
#endif
            float128 m1 = {0.0f, 0.0f};
#if defined(READ2) || defined(READ2_ONLY)
            float128 m2 = {0.0f, 0.0f};
#endif
            for (int s = 0; s < S; ++s) {
                const int5 sc = {128 * b, s, t, 0, 0};
                const float128 xs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, streams_in));
#if !defined(READ1_ONLY) && !defined(READ2_ONLY)
                const float128 ns = MAC2(u, w_fac[s], w_fac[s], MUL2(xs, r_fac[s], r_fac[s]));
                const bfloat128 nsb = v_convert_f32_to_bf16_all_b(ns, SW_RHNE);
                v_bf16_st_tnsr(sc, streams_out, nsb);
                const float128 nsf = v_convert_bf16_to_f32_all_b(nsb);
#else
                const float128 nsf = xs;
#endif
                m1 = MAC2(nsf, f1[s], f1[s], m1);
#if defined(READ2) || defined(READ2_ONLY)
                m2 = MAC2(nsf, f2[s], f2[s], m2);
#endif
            }
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b(m1, SW_RHNE);
            MIX1[b] = mb1;
            const float128 xf1 = v_convert_bf16_to_f32_all_b(mb1);
            a1 = MAC2(xf1, xf1.v1, xf1.v2, a1);
#if defined(READ2) || defined(READ2_ONLY)
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b(m2, SW_RHNE);
            MIX2[b] = mb2;
            const float128 xf2 = v_convert_bf16_to_f32_all_b(mb2);
            a2 = MAC2(xf2, xf2.v1, xf2.v2, a2);
#endif
        }
        const float64 irms1 = ik_rsqrt(REDUCE64(a1.v1 + a1.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#if defined(READ2) || defined(READ2_ONLY)
        const float64 irms2 = ik_rsqrt(REDUCE64(a2.v1 + a2.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#endif
        ushort128 umax0 = (ushort128)0u, umax1 = (ushort128)0u;
        for (int b = 0; b < NB; b += 2) {
            const float128 xf1_0 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1_0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1_0 = MUL2(MUL2(xf1_0, irms1, irms1), wf1_0.v1, wf1_0.v2);
            const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(y1_0, SW_RHNE);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, yb0);
            MIX1[b] = yb0;
            umax0 = v_u16_max_b(umax0, (*(const ushort128*)&yb0) & abs_mask);

            const float128 xf1_1 = v_convert_bf16_to_f32_all_b(MIX1[b + 1]);
            const float128 wf1_1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * (b + 1), 0, 0, 0, 0}), norm1_w));
            const float128 y1_1 = MUL2(MUL2(xf1_1, irms1, irms1), wf1_1.v1, wf1_1.v2);
            const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(y1_1, SW_RHNE);
            v_bf16_st_tnsr(((int5){128 * (b + 1), t, 0, 0, 0}), out1, yb1);
            MIX1[b + 1] = yb1;
            umax1 = v_u16_max_b(umax1, (*(const ushort128*)&yb1) & abs_mask);

#if defined(READ2) || defined(READ2_ONLY)
            const float128 xf2_0 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2_0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2_0 = MUL2(MUL2(xf2_0, irms2, irms2), wf2_0.v1, wf2_0.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2_0, SW_RHNE));

            const float128 xf2_1 = v_convert_bf16_to_f32_all_b(MIX2[b + 1]);
            const float128 wf2_1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * (b + 1), 0, 0, 0, 0}), norm2_w));
            const float128 y2_1 = MUL2(MUL2(xf2_1, irms2, irms2), wf2_1.v1, wf2_1.v2);
            v_bf16_st_tnsr(((int5){128 * (b + 1), t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2_1, SW_RHNE));
#endif
        }

        const ushort128 umax_b = v_u16_max_b(umax0, umax1);
        const float128 af = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&umax_b);
        const uint64 u_pair = v_u32_max_b(*(const uint64*)&af.v1, *(const uint64*)&af.v2);
        const float64 amax = dual_max_reduce64_mag(*(const float64*)&u_pair, P8, P4, P2, P1);
        const float128 sc = dual_pow2_fp8_scale(amax);
        const float64 sx = sc.v1, inv_sx = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sx);

        float128 inv_pair;
        inv_pair.v1 = inv_sx;
        inv_pair.v2 = inv_sx;
        const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b(inv_pair, SW_RHNE);

        int5 oc = {0, t, 0, 0, 0};
        int g = 0;
        for (; g + 2 <= NG; g += 2) {
            const bfloat128 lo0 = v_bf16_mul_b(MIX1[2 * g], inv_bf);
            const bfloat128 hi0 = v_bf16_mul_b(MIX1[2 * g + 1], inv_bf);
            const bfloat128 lo1 = v_bf16_mul_b(MIX1[2 * g + 2], inv_bf);
            const bfloat128 hi1 = v_bf16_mul_b(MIX1[2 * g + 3], inv_bf);
            F8_ROW(oc, out1_fp8, lo0, hi0); oc[0] += 256;
            F8_ROW(oc, out1_fp8, lo1, hi1); oc[0] += 256;
        }
        if (g < NG) {
            const bfloat128 lo0 = v_bf16_mul_b(MIX1[2 * g], inv_bf);
            const bfloat128 hi0 = v_bf16_mul_b(MIX1[2 * g + 1], inv_bf);
            F8_ROW(oc, out1_fp8, lo0, hi0);
        }
    }
}
#endif
#else

// ---- Single-input scaled wide-residual write + next read(s) + RMSNorm(s) (-DSCALED_UPD) ----
// Fuses nc_wres_write_s (update_raw * s_w * s_a) with next-block BF16 / FP8-143 / dual read_norm(s)
// in one pass over the S residual streams (0 SFU lookups -> 80 KiB Large VLM, bit-exact to
// nc_wres_write_s + nc_wres_read[2]_norm[_fp8|_dual]).

#if defined(READ1_FP8) || defined(DUAL1)
static inline float64 wrs_max_reduce64_mag(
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

static inline float128 wrs_pow2_fp8_scale(float64 amax)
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
#endif

#if defined(DUAL1) && defined(READ2)
void main(tensor streams_in, tensor update_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(DUAL1)
void main(tensor streams_in, tensor update_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(READ1_FP8)
void main(tensor streams_in, tensor update_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1_fp8, tensor act_scale,
          int max_forget_bits, int eps_bits)
#elif defined(READ2)
void main(tensor streams_in, tensor update_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor read2_logit, tensor norm2_w,
          tensor streams_out, tensor out1, tensor out2,
          int max_forget_bits, int eps_bits)
#else
void main(tensor streams_in, tensor update_raw, tensor s_w, tensor s_a,
          tensor write_logit, tensor retention_logit,
          tensor read1_logit, tensor norm1_w,
          tensor streams_out, tensor out1,
          int max_forget_bits, int eps_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams_in, 0);
    const int S = get_dim_size(streams_in, 1);
    const int NB = H / 128;
    if (S > MAX_STREAMS || NB > MAX_BLOCKS) return;
#if defined(READ1_FP8) || defined(DUAL1)
    if ((H & 255) != 0) return;
    const int NG = H / 256;
    const ushort128 abs_mask = (ushort128)0x7FFFu;
#endif
    const float max_forget = *(const float*)&max_forget_bits;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    float64 w_fac[MAX_STREAMS], r_fac[MAX_STREAMS], f1[MAX_STREAMS];
#ifdef READ2
    float64 f2[MAX_STREAMS];
#endif
    for (int s = 0; s < S; ++s) {
        const float wl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), write_logit));
        const float rl = s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), retention_logit));
        w_fac[s] = (float64)2.0f * vec_sigmoid_scalar(wl);
        r_fac[s] = (float64)1.0f - (float64)max_forget * vec_sigmoid_scalar(-rl);
        f1[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read1_logit)));
#ifdef READ2
        f2[s] = vec_sigmoid_scalar(s_f32_ld_g(gen_addr(((int5){s, 0, 0, 0, 0}), read2_logit)));
#endif
    }

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        const float64 sa = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_a);
        float128 a1 = {0.0f, 0.0f};
#ifdef READ2
        float128 a2 = {0.0f, 0.0f};
#endif
        for (int b = 0; b < NB; ++b) {
            const int5 uc = {128 * b, t, 0, 0, 0};
            const float128 sw = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s_w));
            const float128 ur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update_raw, SW_L0CS));
            const float128 u = MUL2(MUL2(ur, sw.v1, sw.v2), sa, sa);
            float128 m1 = {0.0f, 0.0f};
#ifdef READ2
            float128 m2 = {0.0f, 0.0f};
#endif
            for (int s = 0; s < S; ++s) {
                const int5 sc = {128 * b, s, t, 0, 0};
                const float128 xs = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(sc, streams_in, SW_L0CS));
                const float128 ns = MAC2(u, w_fac[s], w_fac[s], MUL2(xs, r_fac[s], r_fac[s]));
                const bfloat128 nsb = v_convert_f32_to_bf16_all_b(ns, SW_RHNE);
                v_bf16_st_tnsr(sc, streams_out, nsb);
                // Convert back from BF16 in register to match separate write_s -> read_norm bit-for-bit.
                const float128 nsf = v_convert_bf16_to_f32_all_b(nsb);
                m1 = MAC2(nsf, f1[s], f1[s], m1);
#ifdef READ2
                m2 = MAC2(nsf, f2[s], f2[s], m2);
#endif
            }
            const bfloat128 mb1 = v_convert_f32_to_bf16_all_b(m1, SW_RHNE);
            MIX1[b] = mb1;
            const float128 xf1 = v_convert_bf16_to_f32_all_b(mb1);
            a1 = MAC2(xf1, xf1.v1, xf1.v2, a1);
#ifdef READ2
            const bfloat128 mb2 = v_convert_f32_to_bf16_all_b(m2, SW_RHNE);
            MIX2[b] = mb2;
            const float128 xf2 = v_convert_bf16_to_f32_all_b(mb2);
            a2 = MAC2(xf2, xf2.v1, xf2.v2, a2);
#endif
        }
        const float64 irms1 = ik_rsqrt(REDUCE64(a1.v1 + a1.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#ifdef READ2
        const float64 irms2 = ik_rsqrt(REDUCE64(a2.v1 + a2.v2, P8, P4, P2, P1) * (float64)inv_h + (float64)eps);
#endif
#if defined(READ1_FP8) || defined(DUAL1)
        ushort128 umax0 = (ushort128)0u, umax1 = (ushort128)0u;
        for (int b = 0; b < NB; b += 2) {
            const float128 xf1_0 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1_0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1_0 = MUL2(MUL2(xf1_0, irms1, irms1), wf1_0.v1, wf1_0.v2);
            const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(y1_0, SW_RHNE);
#ifdef DUAL1
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, yb0);
#endif
            MIX1[b] = yb0;
            umax0 = v_u16_max_b(umax0, (*(const ushort128*)&yb0) & abs_mask);

            const float128 xf1_1 = v_convert_bf16_to_f32_all_b(MIX1[b + 1]);
            const float128 wf1_1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * (b + 1), 0, 0, 0, 0}), norm1_w));
            const float128 y1_1 = MUL2(MUL2(xf1_1, irms1, irms1), wf1_1.v1, wf1_1.v2);
            const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(y1_1, SW_RHNE);
#ifdef DUAL1
            v_bf16_st_tnsr(((int5){128 * (b + 1), t, 0, 0, 0}), out1, yb1);
#endif
            MIX1[b + 1] = yb1;
            umax1 = v_u16_max_b(umax1, (*(const ushort128*)&yb1) & abs_mask);

#ifdef READ2
            const float128 xf2_0 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2_0 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2_0 = MUL2(MUL2(xf2_0, irms2, irms2), wf2_0.v1, wf2_0.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2_0, SW_RHNE));

            const float128 xf2_1 = v_convert_bf16_to_f32_all_b(MIX2[b + 1]);
            const float128 wf2_1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * (b + 1), 0, 0, 0, 0}), norm2_w));
            const float128 y2_1 = MUL2(MUL2(xf2_1, irms2, irms2), wf2_1.v1, wf2_1.v2);
            v_bf16_st_tnsr(((int5){128 * (b + 1), t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2_1, SW_RHNE));
#endif
        }

        const ushort128 umax_b = v_u16_max_b(umax0, umax1);
        const float128 af = v_convert_bf16_to_f32_all_b(*(const bfloat128*)&umax_b);
        const uint64 u_pair = v_u32_max_b(*(const uint64*)&af.v1, *(const uint64*)&af.v2);
        const float64 amax = wrs_max_reduce64_mag(*(const float64*)&u_pair, P8, P4, P2, P1);
        const float128 sc = wrs_pow2_fp8_scale(amax);
        const float64 sx = sc.v1, inv_sx = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sx);

        float128 inv_pair;
        inv_pair.v1 = inv_sx;
        inv_pair.v2 = inv_sx;
        const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b(inv_pair, SW_RHNE);

        int5 oc = {0, t, 0, 0, 0};
        int g = 0;
        for (; g + 2 <= NG; g += 2) {
            const bfloat128 lo0 = v_bf16_mul_b(MIX1[2 * g], inv_bf);
            const bfloat128 hi0 = v_bf16_mul_b(MIX1[2 * g + 1], inv_bf);
            const bfloat128 lo1 = v_bf16_mul_b(MIX1[2 * g + 2], inv_bf);
            const bfloat128 hi1 = v_bf16_mul_b(MIX1[2 * g + 3], inv_bf);
            F8_ROW(oc, out1_fp8, lo0, hi0); oc[0] += 256;
            F8_ROW(oc, out1_fp8, lo1, hi1); oc[0] += 256;
        }
        if (g < NG) {
            const bfloat128 lo0 = v_bf16_mul_b(MIX1[2 * g], inv_bf);
            const bfloat128 hi0 = v_bf16_mul_b(MIX1[2 * g + 1], inv_bf);
            F8_ROW(oc, out1_fp8, lo0, hi0);
        }
#else
        for (int b = 0; b < NB; ++b) {
            const float128 xf1 = v_convert_bf16_to_f32_all_b(MIX1[b]);
            const float128 wf1 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm1_w));
            const float128 y1 = MUL2(MUL2(xf1, irms1, irms1), wf1.v1, wf1.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out1, v_convert_f32_to_bf16_all_b(y1, SW_RHNE));
#ifdef READ2
            const float128 xf2 = v_convert_bf16_to_f32_all_b(MIX2[b]);
            const float128 wf2 = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm2_w));
            const float128 y2 = MUL2(MUL2(xf2, irms2, irms2), wf2.v1, wf2.v2);
            v_bf16_st_tnsr(((int5){128 * b, t, 0, 0, 0}), out2, v_convert_f32_to_bf16_all_b(y2, SW_RHNE));
#endif
        }
#endif
    }
}
#endif
