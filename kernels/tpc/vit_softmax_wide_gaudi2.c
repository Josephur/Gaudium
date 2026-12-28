// vit_softmax_wide: attention weights of a vision encoder supporting up to 16,384 keys (1540x1540 @ patch 14 = 12,100).
// Uses 2-pass Large-VLM cache E[256] (64 KiB <= 80 KiB VLM, zero SFU LUTs) for every key count up to 16,384,
// a degree-4 minimax exp2 polynomial (max rel error < 7.2e-6 vs BF16 3.9e-3, zero SFU LUTs), and 256-key unrolled stores.
//  in0 s f32 {K, R}: scores   in1 r i32 {2, R}: first key and end of each row's range, 0 <= first < end <= K <= 16384
//  out0 p bf16 {K, R}: within every 128 keys, key i < 64 is at lane 2 i and key 64 + i at lane 2 i + 1.   K a multiple of 128
// index space {R}
#include "vit_common.h"
__local__ float64 E[256];
static inline float64 reciprocal(float64 a)
{
    int64 bits = v_i32_sub_b(0x7ef311c7, *(int64*)&a);
    float64 q = *(float64*)&bits;
    for (int i = 0; i < 4; ++i) q = q + q * (1.0f - a * q);
    return q;
}
// e^(s - m) = 2^(s * log2(e) + (-m * log2(e))) using a degree-4 Chebyshev polynomial on [-0.5, 0.5] (zero SFU LUT).
#define EXP2_FAST(s_, neg_ml2_) ({ \
    float64 _x = v_f32_max_b(v_f32_mac_b((s_), 1.44269504088896341f, (neg_ml2_), 0, 1, 0), -126.0f); \
    float64 _z = v_f32_nearbyint_b(_x, SW_RHNE, 0, 1, 0); \
    float64 _f = _x - _z; \
    float64 _p = v_f32_mac_b(_f, 0.009666369f, (float64)0.055921976f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _f, (float64)0.240223490f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _f, (float64)0.693121045f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _f, (float64)1.000000000f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
void main(tensor s, tensor r, tensor p)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int K = get_dim_size(s, 0);
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATTERNS
    float128 none; none.v1 = (float64)0.f; none.v2 = (float64)0.f;
    const bfloat128 zero = v_convert_f32_to_bf16_all_b(none);
#define SCORE(k_) v_f32_ld_tnsr_b(((int5){(k_), row, 0, 0, 0}), s)
#define MASKED(k_, x_, f_) ({ const int64 _k = lane + (k_); float64 _x = v_f32_sel_less_i32_b(_k, hi, (x_), (f_)); v_f32_sel_geq_i32_b(_k, lo, _x, (f_)); })
#define EDGE_MAX(k_) { m0 = v_f32_max_b(m0, MASKED(k_, SCORE(k_), -1e30f)); m1 = v_f32_max_b(m1, MASKED((k_) + 64, SCORE((k_) + 64), -1e30f)); }
#define EDGE_EXP_CACHE(k_) { \
    const float64 _a = MASKED(k_, EXP2_FAST(MASKED(k_, SCORE(k_), -1e30f), neg_ml2), 0.f); \
    const float64 _b = MASKED((k_) + 64, EXP2_FAST(MASKED((k_) + 64, SCORE((k_) + 64), -1e30f), neg_ml2), 0.f); \
    const int _at = ((k_) - first) >> 6; E[_at] = _a; E[_at + 1] = _b; t0 = t0 + _a; t1 = t1 + _b; }
#define STORE_CACHE(k_) { const int _at = ((k_) - first) >> 6; float128 _w; _w.v1 = E[_at] * inv; _w.v2 = E[_at + 1] * inv; \
    v_bf16_st_tnsr(((int5){(k_), row, 0, 0, 0}), p, v_convert_f32_to_bf16_all_b(_w)); }
    for (int row = idx[0]; row < idx[0] + isz[0]; ++row) {
        const int lo = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, row, 0, 0, 0}), r));
        const int hi = s_i32_ld_g((__global__ int*)gen_addr(((int5){1, row, 0, 0, 0}), r));
        const int first = lo & ~127, end = (hi + 127) & ~127;
        const int a = s_i32_min((lo + 127) & ~127, end), b = s_i32_max(hi & ~127, a), c = a + ((b - a) & ~255);
        float64 m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
        for (int k = first; k < a; k += 128) EDGE_MAX(k)
        for (int k = a; k < c; k += 256) {
            m0 = v_f32_max_b(m0, SCORE(k));
            m1 = v_f32_max_b(m1, SCORE(k + 64));
            m2 = v_f32_max_b(m2, SCORE(k + 128));
            m3 = v_f32_max_b(m3, SCORE(k + 192));
        }
        for (int k = c; k < end; k += 128) EDGE_MAX(k)
        const float64 m = REDUCE_MAX(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)));
        const float64 neg_ml2 = m * -1.44269504088896341f;
        for (int k = 0; k < first; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
        float64 t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
        for (int k = first; k < a; k += 128) EDGE_EXP_CACHE(k)
        for (int k = a; k < c; k += 256) {
            const int at = (k - first) >> 6;
            const float64 e0 = EXP2_FAST(SCORE(k), neg_ml2);
            const float64 e1 = EXP2_FAST(SCORE(k + 64), neg_ml2);
            E[at] = e0; E[at + 1] = e1; t0 = t0 + e0; t1 = t1 + e1;
            const float64 e2 = EXP2_FAST(SCORE(k + 128), neg_ml2);
            const float64 e3 = EXP2_FAST(SCORE(k + 192), neg_ml2);
            E[at + 2] = e2; E[at + 3] = e3; t2 = t2 + e2; t3 = t3 + e3;
        }
        for (int k = c; k < end; k += 128) EDGE_EXP_CACHE(k)
        const float64 inv = reciprocal(REDUCE_ADD((t0 + t1) + (t2 + t3)));
        const int end2 = first + ((end - first) & ~255);
        for (int k = first; k < end2; k += 256) {
            const int at = (k - first) >> 6;
            float128 w0, w1;
            w0.v1 = E[at] * inv; w0.v2 = E[at + 1] * inv;
            v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, v_convert_f32_to_bf16_all_b(w0));
            w1.v1 = E[at + 2] * inv; w1.v2 = E[at + 3] * inv;
            v_bf16_st_tnsr(((int5){k + 128, row, 0, 0, 0}), p, v_convert_f32_to_bf16_all_b(w1));
        }
        for (int k = end2; k < end; k += 128) STORE_CACHE(k)
        for (int k = end; k < K; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
    }
}
