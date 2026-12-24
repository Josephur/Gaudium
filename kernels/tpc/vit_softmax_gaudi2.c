// vit_softmax: attention weights of a vision encoder. Every query row attends to one contiguous range of keys (its image, or
// its window of the image); the weights outside the range are zero. A row's exponentials stay in local memory between their sum and
// their division (32 KiB: the kernel reads no lookup table, which would leave it 16). Blocks of keys inside the row's range skip the
// mask, and two of them are in flight at once.
//  in0 s f32 {K, R}: scores   in1 r i32 {2, R}: first key and end of each row's range, 0 <= first < end <= K <= 8192
//  out0 p bf16 {K, R}: within every 128 keys, key i < 64 is at lane 2 i and key 64 + i at lane 2 i + 1.   K a multiple of 128
// index space {R}
#include "vit_common.h"
__local__ float64 E[128];
// 1 / a for a normal a > 0: each step squares the error of the first guess, at most an eighth
static inline float64 reciprocal(float64 a)
{
    int64 bits = v_i32_sub_b(0x7ef311c7, *(int64*)&a);
    float64 q = *(float64*)&bits;
    for (int i = 0; i < 4; ++i) q = q + q * (1.0f - a * q);
    return q;
}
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
// x where the row attends to key k + lane, else f
#define MASKED(k_, x_, f_) ({ const int64 _k = lane + (k_); float64 _x = v_f32_sel_less_i32_b(_k, hi, (x_), (f_)); v_f32_sel_geq_i32_b(_k, lo, _x, (f_)); })
#define EDGE_MAX(k_) { m0 = v_f32_max_b(m0, MASKED(k_, SCORE(k_), -1e30f)); m1 = v_f32_max_b(m1, MASKED((k_) + 64, SCORE((k_) + 64), -1e30f)); }
#define EDGE_EXP(k_) { const float64 _a = MASKED(k_, EXPD(MASKED(k_, SCORE(k_), -1e30f) - m), 0.f), \
        _b = MASKED((k_) + 64, EXPD(MASKED((k_) + 64, SCORE((k_) + 64), -1e30f) - m), 0.f); \
        E[(k_) >> 6] = _a; E[((k_) >> 6) + 1] = _b; t0 = t0 + _a; t1 = t1 + _b; }
#define STORE(k_) { float128 _w; _w.v1 = E[(k_) >> 6] * inv; _w.v2 = E[((k_) >> 6) + 1] * inv; \
        v_bf16_st_tnsr(((int5){(k_), row, 0, 0, 0}), p, v_convert_f32_to_bf16_all_b(_w)); }
    for (int row = idx[0]; row < idx[0] + isz[0]; ++row) {
        const int lo = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, row, 0, 0, 0}), r));
        const int hi = s_i32_ld_g((__global__ int*)gen_addr(((int5){1, row, 0, 0, 0}), r));
        const int first = lo & ~127, end = (hi + 127) & ~127;
        // the blocks of 128 keys that lie in the range whole: a .. b, in pairs up to c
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
        float64 t0 = 0.f, t1 = 0.f;
        for (int k = first; k < a; k += 128) EDGE_EXP(k)
        for (int k = a; k < c; k += 256) {
            const int at = k >> 6;
            const float64 x0 = SCORE(k) - m, x1 = SCORE(k + 64) - m, x2 = SCORE(k + 128) - m, x3 = SCORE(k + 192) - m;
            const float64 e0 = EXPD(x0), e1 = EXPD(x1);
            E[at] = e0; E[at + 1] = e1;
            t0 = t0 + e0; t1 = t1 + e1;
            const float64 e2 = EXPD(x2), e3 = EXPD(x3);
            E[at + 2] = e2; E[at + 3] = e3;
            t0 = t0 + e2; t1 = t1 + e3;
        }
        for (int k = c; k < end; k += 128) EDGE_EXP(k)
        const float64 inv = reciprocal(REDUCE_ADD(t0 + t1));
        for (int k = 0; k < first; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
        for (int k = first; k < end; k += 128) STORE(k)
        for (int k = end; k < K; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
    }
}
