// -DGATE_SIGMOID build (qwen4_exp / Qwen3.8-Flash-Next): the output gate is sigmoid(z) instead of silu(z) = z * sigmoid(z)
#ifdef GATE_SIGMOID
#define GATE(z) v_sigmoid_f32(z)
#else
#define GATE(z) ((z) * v_sigmoid_f32(z))
#endif
#include "gdn_shape.h"   // GDN_HK, GDN_REP, GDN_HV, GDN_QKV: compile-time head counts (issue #7); the defaults are Qwen3.8-27B's
// Row-parallel gated RMSNorm over the chunked tensor {128, 2C, HV, NCH}.
// The index space assigns one head and up to RG rows to each point.
#include "gdn_norm_rows.h"
#ifndef GB
#define GB 16   // rows per LUT phase (feature/prefill-tpc: -DGB=32/64 variants trade VLM for fewer table switches)
#endif
__local__ float64 RBUF[GB];

void main(tensor o, tensor qkvz, tensor norm_w, tensor core, int T, int flags, int RG)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const float eps = 1e-6f, inv_n = 1.0f / 128.0f;
    int5 wc = {0, 0, 0, 0, 0};
    float64 wa = v_f32_ld_tnsr_b(wc, norm_w); wc[0] = 64; float64 wb = v_f32_ld_tnsr_b(wc, norm_w);
    const int CH = flags >> 16;
    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
      for (int rg = idx[1]; rg < idx[1] + isz[1]; ++rg) {
        const int t0 = rg * RG, t1 = (t0 + RG < T) ? t0 + RG : T;
        for (int tb = t0; tb < t1; tb += GB) {
            const int n = (tb + GB < t1) ? GB : t1 - tb;
            // The packed reduction requires 16 consecutive rows of one chunk.
            // Keep the scalar row path for a short group or a chunk crossing.
            const int m = tb % CH;
            if (n == 16 && m + 16 <= CH) {
                const uint64 lane = read_lane_id_4b_b();
                const float64 ss = tree16(o, m, h, tb / CH, lane & 8, lane & 4, lane & 2, lane & 1, P8, P4, P2, P1);
                const float64 inv = v_rsqrt_f32(ss * inv_n + eps);
                // The four butterfly stages leave row j at its bit-reversed lane.
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int src = ((j & 1) << 3) | ((j & 2) << 1) | ((j & 4) >> 1) | ((j & 8) >> 3);
                    RBUF[j] = v_f32_shuffle_b(inv, bcast_pat(src), 0, inv);
                }
            } else {
                #pragma unroll 2
                for (int i = 0; i < n; ++i) {
                    const int t = tb + i;
                    int5 oc = {0, t % CH, h, t / CH, 0};
                    const float64 a = v_f32_ld_tnsr_b(oc, o);
                    oc[0] = 64;
                    const float64 b = v_f32_ld_tnsr_b(oc, o);
                    const float64 ss = REDUCE64(a * a + b * b, P8, P4, P2, P1);
                    RBUF[i] = v_rsqrt_f32(ss * inv_n + eps);
                }
            }
#pragma unroll 4
            for (int i = 0; i < n; ++i) {   // phase B: tanh table
                const int t = tb + i;
                int5 oc = {0, t % CH, h, t / CH, 0};
                float64 oa = v_f32_ld_tnsr_b(oc, o); oc[0] = 64; float64 ob = v_f32_ld_tnsr_b(oc, o);
                float64 r = RBUF[i];
                int5 zc = {GDN_QKV + 128 * h, t, 0, 0, 0};
                float128 z = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, qkvz));
                float128 res;
                res.v1 = (oa * r) * wa * GATE(z.v1);
                res.v2 = (ob * r) * wb * GATE(z.v2);
                int5 cc = {128 * h, t, 0, 0, 0};
                v_bf16_st_tnsr(cc, core, v_convert_f32_to_bf16_all_b(res));
            }
        }
      }
    }
}
