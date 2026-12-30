// gaudium_nc_wres_{init,read_norm,write,write2}: NemoChonk S-stream wide residual operations (S = 3, any S <= 8).
//
// Residual stream layout: streams bf16 {H, S, T} (H multiple of 128; e.g. 3072 Nano, 5632 Flash).
// Separate input/output stream buffers for write (never read-modify-write one buffer in one launch).
//
// Builds:
//   -DINIT      (nc_wres_init):      embed bf16 {H, T} -> streams bf16 {H, S, T} (broadcast to all S streams).
//                                    Index space: {H / 128, T}. No scalars.
//   -DREAD_NORM (nc_wres_read_norm): streams bf16 {H, S, T}, read_logit f32 {S}, norm_w bf16 {H}
//                                    -> out bf16 {H, T}:
//                                      factor[s] = sigmoid_f32(read_logit[s])
//                                      mix[c]    = bf16_rne(sum_s factor[s] * streams[c, s, t])
//                                      out[c]    = bf16_rne(mix[c] * rsqrt(mean(mix^2) + eps) * norm_w[c])
//                                    Index space: {T}. Scalar: eps_bits.
//   -DWRITE     (nc_wres_write):     streams_in bf16 {H, S, T}, update bf16 {H, T},
//                                    write_logit f32 {S}, retention_logit f32 {S}
//                                    -> streams_out bf16 {H, S, T}:
//                                      w[s]   = 2.0 * sigmoid_f32(write_logit[s])
//                                      ret[s] = 1.0 - max_forget * sigmoid_f32(-retention_logit[s])
//                                      streams_out[c, s, t] = bf16_rne(streams_in[c, s, t] * ret[s] + update[c, t] * w[s])
//                                    Index space: {H / 128, T}. Scalar: max_forget_bits.
//   -DWRITE -DEXTRA (nc_wres_write2): adds extra_update bf16 {H, T} before write (routed + shared MoE output).
#include "ik_common.h"

#define MAX_STREAMS 8
#define MAX_BLOCKS 64   // up to H = 8192 (Nano 24, Flash 44) in VLM (16 KiB)

#ifndef INIT
static inline float64 stream_gates(float64 v)
{
    const float64 ax = v_f32_abs_b(v);
    const float64 e = EXPD(-ax);
    const float64 r = ik_recip(1.0f + e);
    // All gates fit in one group. Broadcast it for per-stream shuffles.
    const float64 x = v_f32_sel_less_f32_b(v, 0.0f, e * r, r);
    return v_f32_mov_dual_group_all_b(x, 0xFFFFFFFF, 0, 0, 0, 0, WRA, x);
}
#endif

#if defined(INIT)
void main(tensor embed, tensor streams_out)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int S = get_dim_size(streams_out, 1);
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        // Broadcast one loaded block to the three consecutive planes.
        if (S == 3) {
            int5 src = {128 * off[0], t, 0, 0, 0};
            int5 dst = {128 * off[0], 0, t, 0, 0};
            const int5 step = {128, 0, 0, 0, 0};
#pragma unroll 2
            for (int b = 0; b < sz[0]; ++b) {
                const bfloat128 e = v_bf16_ld_tnsr_b(src, embed);
#pragma unroll
                for (int i = 0; i < 3; ++i)
                    v_bf16_st_tnsr(dst + (int5){0, i, 0, 0, 0}, streams_out, e);
                src += step;
                dst += step;
            }
        } else {
            for (int b = off[0]; b < off[0] + sz[0]; ++b) {
                const bfloat128 e = v_bf16_ld_tnsr_b(((int5){128 * b, t, 0, 0, 0}), embed);
                for (int i = 0; i < S; ++i)
                    v_bf16_st_tnsr(((int5){128 * b, i, t, 0, 0}), streams_out, e);
            }
        }
    }
}
#elif defined(READ_NORM)
// MIX_F32 (32 KiB) + NW_VLM (32 KiB) = 64 KiB <= 80 KiB Large VLM (zero SFU LUTs!).
__local__ float64 MIX_F32[2 * MAX_BLOCKS];
__local__ float64 NW_VLM[2 * MAX_BLOCKS];

static inline float128 mix_stream(tensor streams, int b, int s, int t, float64 factor, float128 acc)
{
    const int5 at = {128 * b, s, t, 0, 0};
    const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, streams, SW_L0CS));
    return v_f32_mac_x2_b(x, factor, factor, acc, 0, 1, 0);
}

static inline float128 finish_mix(int b, float128 m, float128 sum)
{
    const bfloat128 rounded = v_convert_f32_to_bf16_all_b(m, SW_RHNE);
    const float128 x = v_convert_bf16_to_f32_all_b(rounded);
    MIX_F32[2 * b] = x.v1; MIX_F32[2 * b + 1] = x.v2;
    return v_f32_mac_x2_b(x, x.v1, x.v2, sum, 0, 1, 0);
}

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out, int eps_bits)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(streams, 0);
    const int S = get_dim_size(streams, 1);
    const int NB = H / 128;
    if (S <= 0 || S > MAX_STREAMS || NB > MAX_BLOCKS || sz[0] <= 0) return;
    const float eps = *(const float*)&eps_bits;
    const float inv_h = 1.0f / (float)H;

    // Load & convert norm_w ONCE per core into VLM only when reusing across multiple tokens (prefill).
    // For single-token decode/MTP steps (sz[0] == 1), skip NW_VLM preload and stream norm_w directly.
    const bool cache_nw = sz[0] > 1;
    if (cache_nw) {
        int5 wc = {0, 0, 0, 0, 0};
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 _nw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            NW_VLM[2 * b] = _nw.v1;
            NW_VLM[2 * b + 1] = _nw.v2;
            wc[0] += 128;
        }
    }

    const float64 factors = stream_gates(v_f32_ld_tnsr_partial_b((int5){0}, read_logit, S - 1, 0));
    const float64 f0 = v_f32_shuffle_b(factors, (uchar256)128, 0, factors);
    const float64 f1 = v_f32_shuffle_b(factors, (uchar256)129, 0, factors);
    const float64 f2 = v_f32_shuffle_b(factors, (uchar256)130, 0, factors);

    for (int t = off[0]; t < off[0] + sz[0]; ++t) {
        float128 sum;
        sum.v1 = 0.0f;
        sum.v2 = 0.0f;
        if (S == 3) {
            int5 c0 = {0, 0, t, 0, 0};
            int5 c1 = {0, 1, t, 0, 0};
            int5 c2 = {0, 2, t, 0, 0};
#pragma unroll 4
            for (int b = 0; b < NB; ++b) {
                const float128 x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, streams, SW_L0CS)); c0[0] += 128;
                const float128 x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, streams, SW_L0CS)); c1[0] += 128;
                const float128 x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, streams, SW_L0CS)); c2[0] += 128;
                float128 m; m.v1 = 0.0f; m.v2 = 0.0f; m = v_f32_mac_x2_b(x0, f0, f0, m, 0, 1, 0);
                m = v_f32_mac_x2_b(x1, f1, f1, m, 0, 1, 0);
                m = v_f32_mac_x2_b(x2, f2, f2, m, 0, 1, 0);
                sum = finish_mix(b, m, sum);
            }
        } else {
            for (int b = 0; b < NB; ++b) {
                float128 m;
                m.v1 = 0.0f;
                m.v2 = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const float64 fs = v_f32_shuffle_b(factors, (uchar256)(unsigned char)(128 + s), 0, factors);
                    m = mix_stream(streams, b, s, t, fs, m);
                }
                sum = finish_mix(b, m, sum);
            }
        }
        const float64 mean_sq = REDUCE64(sum.v1 + sum.v2, P8, P4, P2, P1) * (float64)inv_h;
        const float64 inv_rms = ik_rsqrt(mean_sq + (float64)eps);
        int5 oc = {0, t, 0, 0, 0};
        if (cache_nw) {
#pragma unroll 4
            for (int b = 0; b < NB; ++b) {
                float128 xf; xf.v1 = MIX_F32[2 * b]; xf.v2 = MIX_F32[2 * b + 1];
                float128 wf; wf.v1 = NW_VLM[2 * b]; wf.v2 = NW_VLM[2 * b + 1];
                const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(xf, inv_rms, inv_rms), wf.v1, wf.v2);
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y, SW_RHNE));
                oc[0] += 128;
            }
        } else {
            int5 wc = {0, 0, 0, 0, 0};
#pragma unroll 4
            for (int b = 0; b < NB; ++b) {
                float128 xf; xf.v1 = MIX_F32[2 * b]; xf.v2 = MIX_F32[2 * b + 1];
                const float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
                const float128 y = v_f32_mul_x2_b(v_f32_mul_x2_b(xf, inv_rms, inv_rms), wf.v1, wf.v2);
                v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(y, SW_RHNE));
                oc[0] += 128;
                wc[0] += 128;
            }
        }
    }
}
#elif defined(WRITE)
#ifdef EXTRA
void main(tensor streams_in, tensor update, tensor extra_update, tensor write_logit, tensor retention_logit, tensor streams_out, int max_forget_bits)
#else
void main(tensor streams_in, tensor update, tensor write_logit, tensor retention_logit, tensor streams_out, int max_forget_bits)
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
    const int end = off[0] + sz[0];
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        // Advance the row indices together. All three streams share
        // one update, with independent multiply and MAC chains.
        if (S == 3) {
            int5 uc = {128 * off[0], t, 0, 0, 0};
            int5 row = {128 * off[0], 0, t, 0, 0};
            const int5 step = {128, 0, 0, 0, 0};
#pragma unroll 4
            for (int b = 0; b < sz[0]; ++b) {
                float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update));
#ifdef EXTRA
                const float128 ex = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_update));
                u = v_f32_add_x2_b(u, ex.v1, ex.v2);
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
            }
            continue;
        }
        // Reuse the same updates across all residual streams. Group blocks
        // to amortize both gate broadcasts and mask the final partial box.
        for (int base = off[0]; base < end; base += 8) {
            float128 updates[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool valid = base + j < end;
                const int5 uc = {128 * (base + j), t, 0, 0, 0};
                float128 u = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, update, 0, 0, valid));
#ifdef EXTRA
                const float128 ex = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, extra_update, 0, 0, valid));
                u = v_f32_add_x2_b(u, ex.v1, ex.v2);
#endif
                updates[j] = u;
            }
            for (int s = 0; s < S; ++s) {
                const uchar256 pat = (uchar256)(unsigned char)(128 + s);
                const float64 wf = v_f32_shuffle_b(w_fac, pat, 0, w_fac);
                const float64 rf = v_f32_shuffle_b(r_fac, pat, 0, r_fac);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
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
