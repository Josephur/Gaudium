// vit_softmax: attention weights of a vision encoder. Every query row attends to one contiguous range of keys (its image, or
// its window of the image); the weights outside the range are zero.
//  in0 s f32 {K, R}: scores   in1 r i32 {2, R}: first key and end of each row's range, 0 <= first < end <= K
//  out0 p bf16 {K, R}: within every 128 keys, key i < 64 is at lane 2 i and key 64 + i at lane 2 i + 1.   K a multiple of 128
// index space {R}
#include "vit_common.h"
void main(tensor s, tensor r, tensor p)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int K = get_dim_size(s, 0);
    const int64 lane = (int64)read_lane_id_4b_b();
    LANE_PATTERNS
    float128 none; none.v1 = (float64)0.f; none.v2 = (float64)0.f;
    const bfloat128 zero = v_convert_f32_to_bf16_all_b(none);
#define SCORE(k_) ({ const int64 _k = lane + (k_); \
        float64 _x = v_f32_ld_tnsr_b(((int5){(k_), row, 0, 0, 0}), s); \
        _x = v_f32_sel_less_i32_b(_k, hi, _x, -1e30f); v_f32_sel_geq_i32_b(_k, lo, _x, -1e30f); })
#define WEIGHT(k_) ({ const int64 _j = lane + (k_); float64 _w = EXPD(SCORE(k_) - m); \
        _w = v_f32_sel_less_i32_b(_j, hi, _w, 0.f); v_f32_sel_geq_i32_b(_j, lo, _w, 0.f); })
    for (int row = idx[0]; row < idx[0] + isz[0]; ++row) {
        const int lo = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, row, 0, 0, 0}), r));
        const int hi = s_i32_ld_g((__global__ int*)gen_addr(((int5){1, row, 0, 0, 0}), r));
        const int first = lo & ~127, end = (hi + 127) & ~127;
        float64 m0 = -1e30f, m1 = -1e30f;
        for (int k = first; k < end; k += 128) {
            m0 = v_f32_max_b(m0, SCORE(k));
            m1 = v_f32_max_b(m1, SCORE(k + 64));
        }
        const float64 m = REDUCE_MAX(v_f32_max_b(m0, m1));
        float64 t0 = 0.f, t1 = 0.f;
        for (int k = first; k < end; k += 128) {
            t0 = t0 + WEIGHT(k);
            t1 = t1 + WEIGHT(k + 64);
        }
        const float64 inv = RECIP(REDUCE_ADD(t0 + t1));
        for (int k = 0; k < first; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
        for (int k = first; k < end; k += 128) {
            float128 w;
            w.v1 = WEIGHT(k) * inv;
            w.v2 = WEIGHT(k + 64) * inv;
            v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, v_convert_f32_to_bf16_all_b(w));
        }
        for (int k = end; k < K; k += 128) v_bf16_st_tnsr(((int5){k, row, 0, 0, 0}), p, zero);
    }
}
