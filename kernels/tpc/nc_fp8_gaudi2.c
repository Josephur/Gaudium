// gaudium_nc_fp8: NemoChonk Dense-FP8 wide-residual & clamped-ReLU2 kernels using Gaudi 2 fp8_143
// (bias 7, max finite +-240.0) with dynamic per-row upward power-of-two activation scales ({64, T}
// broadcast vectors, 256 B/row for zero cache-line sharing) and per-output-channel power-of-two
// weight scales derived from checkpoint UE8M0 qscale_weight.
//
// Zero calibration files, zero clipping, 100% row-independent.
//
// Builds:
//   -DREAD_NORM_FP8 (nc_wres_read_norm_fp8):
//       streams bf16 {H, S, T}, read_logit f32 {S}, norm_w bf16 {H}
//       -> out_fp8 f8 {H, T}, act_scale f32 {64, T}
//       Index space: {T}. Scalar: eps_bits.  (H multiple of 256, H <= 7168)
//   -DRELU2_FP8 (nc_relu2_fp8):
//       x_raw bf16 {N, T}, s_w1 bf16 {N}, s_x f32 {64, T}
//       -> out_fp8 f8 {N, T}, act_scale f32 {64, T}
//       Index space: {T}. Scalar: clamp_bits. (N multiple of 256; cache up to 6144 channels, recompute the tail)
//   -DWRITE_S (nc_wres_write_s):
//       streams_in bf16 {H, S, T}, update_raw bf16 {H, T}, s_w bf16 {H}, s_a f32 {64, T},
//       write_logit f32 {S}, retention_logit f32 {S}
//       -> streams_out bf16 {H, S, T}
//       Index space: {H / 128, T}. Scalar: max_forget_bits.
//   -DWRITE_S -DEXTRA (nc_wres_write2_s):
//       streams_in bf16 {H, S, T}, update bf16 {H, T} (unscaled routed), extra_raw bf16 {H, T} (raw FP8 shared),
//       s_w bf16 {H}, s_a f32 {64, T}, write_logit f32 {S}, retention_logit f32 {S}
//       -> streams_out bf16 {H, S, T}
//       Index space: {H / 128, T}. Scalar: max_forget_bits.
#include "mxfp4_common.h"
#include "f8_row.h"

#define MAX_STREAMS 8
#define MAX_H_BLOCKS 56   // up to H = 7168 (14 KiB VLM, fits inside 16 KiB Small VLM with SFU LUTs)
#define MAX_A_BLOCKS 48   // up to N = 6144 (12 KiB VLM + 4 KiB spill room)

static inline float64 stream_gates(float64 v)
{
    const float64 ax = v_f32_abs_b(v);
    const float64 e = EXPD(-ax);
    const float64 r = ik_recip(1.0f + e);
    // All gates fit in one group. Broadcast it for per-stream shuffles.
    const float64 x = v_f32_sel_less_f32_b(v, 0.0f, e * r, r);
    return v_f32_mov_dual_group_all_b(x, 0xFFFFFFFF, 0, 0, 0, 0, WRA, x);
}

static inline float64 max_reduce64(float64 v, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P8, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, P1, 0, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 1, 0, 3, 2, WRA, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xFFFFFFFF, 2, 3, 0, 1, WRA, v));
    return v;
}

// Compute exact upward power-of-two scale s = 2^ceil(log2(max(amax / 240.0, 2^-60)))
// and exact reciprocal inv_s = 1 / s = 2^(-e) via integer exponent subtraction (zero SFU).
// Clamps s to <= 2^126 so inv_s >= 2^-126 stays normal. Propagates NaN.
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

#if defined(READ_NORM_FP8)
__local__ bfloat128 MIX_BUF[MAX_H_BLOCKS];

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out_fp8, tensor act_scale, int eps_bits)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams, 0);
    const int S = get_dim_size(streams, 1);
    const int NB = H / 128;
    const int NG = H / 256;
    if (S <= 0 || S > MAX_STREAMS || NB > MAX_H_BLOCKS) return;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    const float64 factors = stream_gates(v_f32_ld_tnsr_partial_b((int5){0}, read_logit, S - 1, 0));
    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        float64 a1 = 0.0f, a2 = 0.0f;
        if (S == 3) {
            float128 ss = {};
            // Keep corresponding streams of adjacent blocks in flight. Round
            // each mixed block once, then accumulate both RMS halves in order.
            const float64 g0 = v_f32_shuffle_b(factors, (uchar256)128, 0, factors);
            const float64 g1 = v_f32_shuffle_b(factors, (uchar256)129, 0, factors);
            const float64 g2 = v_f32_shuffle_b(factors, (uchar256)130, 0, factors);
#pragma unroll 8
            for (int b = 0; b < NB; ++b) {
                float128 mixed = {};
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int5 coord = {128 * b, i, t, 0, 0};
                    const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(coord, streams, SW_L0CS));
                    const float64 gate = i == 0 ? g0 : i == 1 ? g1 : g2;
                    mixed = v_f32_mac_x2_b(v, gate, gate, mixed, 0, 1, 0);
                }
                const bfloat128 mb = v_convert_f32_to_bf16_all_b(mixed, SW_RHNE);
                MIX_BUF[b] = mb;
                const float128 xf = v_convert_bf16_to_f32_all_b(mb);
                ss = v_f32_mac_x2_b(xf, xf.v1, xf.v2, ss, 0, 1, 0);
            }
            a1 = ss.v1;
            a2 = ss.v2;
        } else {
            // Mix adjacent channel blocks together. Each stream gate is broadcast
            // once, and the RMS sum still consumes the rounded blocks in order.
            for (int b = 0; b < NB; b += 8) {
                float128 mix[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    mix[j].v1 = 0.0f;
                    mix[j].v2 = 0.0f;
                }
                for (int s = 0; s < S; ++s) {
                    const float64 fs = v_f32_shuffle_b(factors, (uchar256)(unsigned char)(128 + s), 0, factors);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int5 sc = {128 * (b + j), s, t, 0, 0};
                        const float128 xs = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, streams, 0, 0, b + j < NB));
                        mix[j] = v_f32_mac_x2_b(xs, fs, fs, mix[j], 0, 1, 0);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (b + j >= NB) break;
                    const bfloat128 mb = v_convert_f32_to_bf16_all_b(mix[j], SW_RHNE);
                    MIX_BUF[b + j] = mb;
                    const float128 xf = v_convert_bf16_to_f32_all_b(mb);
                    a1 = MAC1(xf.v1, xf.v1, a1);
                    a2 = MAC1(xf.v2, xf.v2, a2);
                }
            }
        }
        const float64 mean_sq = REDUCE64(a1 + a2, P8, P4, P2, P1) * (float64)inv_h;
        const float64 inv_rms = ik_rsqrt(mean_sq + (float64)eps);

        // Pass 2: apply RMSNorm weight -> overwrite MIX_BUF + track row amax.
        float64 amax = 0.0f;
#pragma unroll 8
        for (int b = 0; b < NB; ++b) {
            const float128 xf = v_convert_bf16_to_f32_all_b(MIX_BUF[b]);
            const float128 wf = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), norm_w));
            const float128 normalized = v_f32_mul_x2_b(xf, inv_rms, inv_rms);
            const float128 y = v_f32_mul_x2_b(normalized, wf.v1, wf.v2);
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y, SW_RHNE);
            MIX_BUF[b] = yb;
            const float128 yf = v_convert_bf16_to_f32_all_b(yb);
            amax = v_f32_max_b(amax, v_f32_abs_b(yf.v1));
            amax = v_f32_max_b(amax, v_f32_abs_b(yf.v2));
            // Preserve NaN in amax.
            amax = v_f32_sel_neq_f32_b(yf.v1, yf.v1, yf.v1, amax);
            amax = v_f32_sel_neq_f32_b(yf.v2, yf.v2, yf.v2, amax);
        }
        amax = max_reduce64(amax, P8, P4, P2, P1);
        const float128 sc = pow2_fp8_scale(amax);
        const float64 sx = sc.v1, inv_sx = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sx);

        // A finite reciprocal is an exact BF16 power of two. Scale the
        // rounded BF16 row directly before the packed FP8 conversion.
        float128 ip;
        ip.v1 = inv_sx; ip.v2 = inv_sx;
        const bfloat128 inv = v_convert_f32_to_bf16_all_b(ip, SW_RHNE);
#pragma unroll 4
        for (int g = 0; g < NG; ++g) {
            const bfloat128 lo = v_bf16_mul_b(MIX_BUF[2*g], inv);
            const bfloat128 hi = v_bf16_mul_b(MIX_BUF[2*g+1], inv);
            F8_ROW(((int5){256 * g, t, 0, 0, 0}), out_fp8, lo, hi);
        }
    }
}

#elif defined(RELU2_FP8)
__local__ bfloat128 ACT_BUF[MAX_A_BLOCKS];

static inline float128 activate(tensor x_raw, tensor s_w1, int b, int t, float64 sx,
                                float clamp_scale, float inv_clamp_scale)
{
    const float128 xr = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b(((int5){128 * b, t, 0, 0, 0}), x_raw));
    const float128 sw = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s_w1));
    float128 xf;
    xf.v1 = xr.v1 * sw.v1 * sx;
    xf.v2 = xr.v2 * sw.v2 * sx;
    float128 yf;
    yf.v1 = mxfp4_clamped_relu2_f32(xf.v1, clamp_scale, inv_clamp_scale);
    yf.v2 = mxfp4_clamped_relu2_f32(xf.v2, clamp_scale, inv_clamp_scale);
    return yf;
}

void main(tensor x_raw, tensor s_w1, tensor s_x, tensor out_fp8, tensor act_scale, int clamp_bits)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int N = get_dim_size(x_raw, 0);
    const int NB = N / 128;
    const int NG = N / 256;
    const float clamp_scale = *(const float*)&clamp_bits;
    const float inv_clamp_scale = 1.0f / clamp_scale;
    // Cache whole BF16 pairs. The bounded clamp cannot overflow BF16.
    // Power-of-two scaling commutes with rounding for normal values. Even
    // the maximum upward shift (60) leaves BF16 underflows below FP8 range.
    const bool bounded = clamp_scale > 0.0f && clamp_scale <= 0x1p63f;
    const int cached = NB <= MAX_A_BLOCKS ? NG : (bounded ? MAX_A_BLOCKS / 2 : 0);

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        const float64 sx = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_x);
        // Schedule the two 128-channel activations together. Preserve
        // the per-block maximum order, including the NaN selections.
        float64 amax = 0.0f;
#pragma nounroll
        for (int g = 0; g < NG; ++g) {
            const float128 y0 = activate(x_raw, s_w1, 2 * g, t, sx, clamp_scale, inv_clamp_scale);
            const float128 y1 = activate(x_raw, s_w1, 2 * g + 1, t, sx, clamp_scale, inv_clamp_scale);
            const bfloat128 lo = v_convert_f32_to_bf16_all_b(y0, SW_RHNE);
            const bfloat128 hi = v_convert_f32_to_bf16_all_b(y1, SW_RHNE);
            if (g < cached) {
                ACT_BUF[2 * g] = lo;
                ACT_BUF[2 * g + 1] = hi;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float128 af = v_convert_bf16_to_f32_all_b(j ? hi : lo);
                amax = v_f32_max_b(amax, v_f32_abs_b(af.v1));
                amax = v_f32_max_b(amax, v_f32_abs_b(af.v2));
                amax = v_f32_sel_neq_f32_b(af.v1, af.v1, af.v1, amax);
                amax = v_f32_sel_neq_f32_b(af.v2, af.v2, af.v2, amax);
            }
        }
        amax = max_reduce64(amax, P8, P4, P2, P1);
        const float128 sc = pow2_fp8_scale(amax);
        const float64 sa = sc.v1, inv_sa = sc.v2;
        v_f32_st_tnsr(((int5){0, t, 0, 0, 0}), act_scale, sa);

#pragma nounroll
        for (int g = 0; g < cached; ++g) {
            const float128 f0 = v_convert_bf16_to_f32_all_b(ACT_BUF[2 * g]);
            const float128 f1 = v_convert_bf16_to_f32_all_b(ACT_BUF[2 * g + 1]);
            float128 s0, s1;
            s0.v1 = f0.v1 * inv_sa; s0.v2 = f0.v2 * inv_sa;
            s1.v1 = f1.v1 * inv_sa; s1.v2 = f1.v2 * inv_sa;
            const bfloat128 lo = v_convert_f32_to_bf16_all_b(s0, SW_RHNE);
            const bfloat128 hi = v_convert_f32_to_bf16_all_b(s1, SW_RHNE);
            F8_ROW(((int5){256 * g, t, 0, 0, 0}), out_fp8, lo, hi);
        }
#pragma nounroll
        for (int g = cached; g < NG; ++g) {
            const float128 y0 = activate(x_raw, s_w1, 2 * g, t, sx, clamp_scale, inv_clamp_scale);
            const float128 y1 = activate(x_raw, s_w1, 2 * g + 1, t, sx, clamp_scale, inv_clamp_scale);
            const bfloat128 lo = v_convert_f32_to_bf16_all_b(MUL2(y0, inv_sa, inv_sa), SW_RHNE);
            const bfloat128 hi = v_convert_f32_to_bf16_all_b(MUL2(y1, inv_sa, inv_sa), SW_RHNE);
            F8_ROW(((int5){256 * g, t, 0, 0, 0}), out_fp8, lo, hi);
        }
    }
}

#elif defined(WRITE_S)
#ifdef EXTRA
void main(
    tensor streams_in,
    tensor update,
    tensor extra_raw,
    tensor s_w,
    tensor s_a,
    tensor write_logit,
    tensor retention_logit,
    tensor streams_out,
    int max_forget_bits)
#else
void main(
    tensor streams_in,
    tensor update_raw,
    tensor s_w,
    tensor s_a,
    tensor write_logit,
    tensor retention_logit,
    tensor streams_out,
    int max_forget_bits)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int S = get_dim_size(streams_in, 1);
    if (S <= 0 || S > MAX_STREAMS) return;
    const float max_forget = *(const float*)&max_forget_bits;
    const float64 wl = v_f32_ld_tnsr_partial_b((int5){0}, write_logit, S - 1, 0);
    const float64 rl = v_f32_ld_tnsr_partial_b((int5){0}, retention_logit, S - 1, 0);
    const float64 w_fac = (float64)2.0f * stream_gates(wl);
    const float64 r_fac = (float64)1.0f - (float64)max_forget * stream_gates(-rl);
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        const float64 sa = v_f32_ld_tnsr_b(((int5){0, t, 0, 0, 0}), s_a);
        // Advance the row indices together. All three streams share
        // one update, with independent multiply and MAC chains.
        if (S == 3) {
            int5 uc = {128 * off[0], t, 0, 0, 0};
            int5 row = {128 * off[0], 0, t, 0, 0};
            int5 wc = {128 * off[0], 0, 0, 0, 0};
            const int5 step = {128, 0, 0, 0, 0};
#pragma unroll 3
            for (int b = 0; b < sz[0]; ++b) {
                const float128 sw = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(wc, s_w));
#ifdef EXTRA
                const float128 u_rt = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
                const float128 ex_r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_raw));
                const float128 extra = v_f32_mul_x2_b(ex_r, sw.v1, sw.v2);
                const float128 u = v_f32_mac_x2_b(extra, sa, sa, u_rt, 0, 1, 0);
#else
                const float128 ur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update_raw));
                const float128 weighted = v_f32_mul_x2_b(ur, sw.v1, sw.v2);
                const float128 u = v_f32_mul_x2_b(weighted, sa, sa);
#endif
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int5 sc = row + (int5){0, i, 0, 0, 0};
                    const float64 wf = v_f32_shuffle_b(w_fac, (uchar256)(128 + i), 0, w_fac);
                    const float64 rf = v_f32_shuffle_b(r_fac, (uchar256)(128 + i), 0, r_fac);
                    const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, streams_in));
                    const float128 y = MAC2(u, wf, wf, MUL2(x, rf, rf));
                    v_bf16_st_tnsr(sc, streams_out, v_convert_f32_to_bf16_all_b(y, SW_RHNE));
                }
                uc += step;
                row += step;
                wc += step;
            }
            continue;
        }
        // Reuse the same updates across all residual streams. Group blocks
        // to amortize both gate broadcasts and mask the final partial box.
        const int end = off[0] + sz[0];
        for (int base = off[0]; base < end; base += 4) {
            float128 updates[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool valid = base + j < end;
                const int5 uc = {128 * (base + j), t, 0, 0, 0};
                const float128 sw = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b(((int5){128 * (base + j), 0, 0, 0, 0}), s_w, 0, 0, valid));
#ifdef EXTRA
                const float128 u_rt = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update, 0, 0, valid));
                const float128 ex_r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_raw, 0, 0, valid));
                const float128 extra = v_f32_mul_x2_b(ex_r, sw.v1, sw.v2);
                updates[j] = v_f32_mac_x2_b(extra, sa, sa, u_rt, 0, 1, 0);
#else
                const float128 ur = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update_raw, 0, 0, valid));
                const float128 weighted = v_f32_mul_x2_b(ur, sw.v1, sw.v2);
                updates[j] = v_f32_mul_x2_b(weighted, sa, sa);
#endif
            }
            for (int s = 0; s < S; ++s) {
                const uchar256 pat = (uchar256)(unsigned char)(128 + s);
                const float64 wf = v_f32_shuffle_b(w_fac, pat, 0, w_fac);
                const float64 rf = v_f32_shuffle_b(r_fac, pat, 0, r_fac);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool valid = base + j < end;
                    const int5 sc = {128 * (base + j), s, t, 0, 0};
                    const bfloat128 xs = v_bf16_ld_tnsr_b(sc, streams_in, 0, 0, valid);
                    const float128 kept = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(xs), rf, rf);
                    const float128 ns = v_f32_mac_x2_b(updates[j], wf, wf, kept, 0, 1, 0);
                    v_bf16_st_tnsr(sc, streams_out, v_convert_f32_to_bf16_all_b(ns, SW_RHNE), 0, valid);
                }
            }
        }
    }
}
#endif
