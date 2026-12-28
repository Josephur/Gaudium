// vit_sandwich: a sublayer's output normed and added to the residual stream, and the norm the next sublayer reads.
//  x' = x + rms(y) g1,   h = rms(x') g2,   rms(v) = v / sqrt(mean(v^2) + eps)
//  in0 x f32 {C, N}   in1 y f32 {C, 2 N}: the results of a row's two parts   in2 g1, in3 g2 f32 {C}   out0 x' f32 {C, N}   out1 h bf16 {C, 2 N}: hi, then lo (vit_parts.h)
//  every f32 tensor but y in the lane order of converted vectors; C a multiple of 128.   scalars: eps (f32 bits), rows: N, or 0 with one row y {C} for all n.   index space {N}
//  -DCLIP: y is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind g2, and h inside pair at + 1.
//  scalar: at, the last
#include "vit_common.h"
#include "vit_parts.h"
#include "clip_bounds.h"
__local__ float64 X[40];
#ifdef CLIP
void main(tensor x, tensor y, tensor g1, tensor g2, tensor bounds, tensor xo, tensor h, int eps_bits, int rows, int at)
#else
void main(tensor x, tensor y, tensor g1, tensor g2, tensor xo, tensor h, int eps_bits, int rows)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(x, 1), C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    if (N <= 0) return;
    LANE_PATTERNS
    PAIR_PATTERNS
    CLIP_BOUNDS(y, at)
    CLIP_BOUNDS(h, at + 1)
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n) {
        float64 a0 = 0.f, a1 = 0.f;
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            float128 d = LD_RESIDUAL(k, n, y, rows);
            d.v1 = CLIP_TO(y, d.v1); d.v2 = CLIP_TO(y, d.v2);
            X[k >> 6] = d.v1; X[(k >> 6) + 1] = d.v2;
            a0 = a0 + d.v1 * d.v1; a1 = a1 + d.v2 * d.v2;
        }
        const float64 s = RSQRT(REDUCE_ADD(a0 + a1) * invc + eps);
        a0 = 0.f; a1 = 0.f;
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            const int5 c0 = {k, n, 0, 0, 0}, c1 = {k + 64, n, 0, 0, 0}, w0 = {k, 0, 0, 0, 0}, w1 = {k + 64, 0, 0, 0, 0};
            const float64 u = v_f32_ld_tnsr_b(c0, x) + X[k >> 6] * s * v_f32_ld_tnsr_b(w0, g1);
            const float64 w = v_f32_ld_tnsr_b(c1, x) + X[(k >> 6) + 1] * s * v_f32_ld_tnsr_b(w1, g1);
            v_f32_st_tnsr(c0, xo, u);
            v_f32_st_tnsr(c1, xo, w);
            X[k >> 6] = u; X[(k >> 6) + 1] = w;
            a0 = a0 + u * u; a1 = a1 + w * w;
        }
        const float64 t = RSQRT(REDUCE_ADD(a0 + a1) * invc + eps);
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            float128 o;
            o.v1 = X[k >> 6] * t * v_f32_ld_tnsr_b(((int5){k, 0, 0, 0, 0}), g2);
            o.v2 = X[(k >> 6) + 1] * t * v_f32_ld_tnsr_b(((int5){k + 64, 0, 0, 0, 0}), g2);
            o.v1 = CLIP_TO(h, o.v1); o.v2 = CLIP_TO(h, o.v2);
            ST_PARTS(((int5){k, n, 0, 0, 0}), h, N, o)
        }
    }
}
