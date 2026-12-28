// vit_residual: a sublayer's output added to the residual stream, and the LayerNorm the next sublayer reads.
//  x' = x + (y + yb),   h = (x' - mean x') / sqrt(var x' + eps) g + b
//  in0 x f32 {C, N}   in1 y f32 {C, 2 N}: the results of a row's two parts   in2 yb, in3 g, in4 b f32 {C}   out0 x' f32 {C, N}   out1 h bf16 {C, 2 N}: hi, then lo (vit_parts.h)
//  every f32 tensor but y in the lane order of converted vectors; C a multiple of 128.   scalars: eps (f32 bits), rows: N, or 0 with one row y {C} for all n.   index space {N}
#include "vit_common.h"
#include "vit_parts.h"
__local__ float64 X[40];
void main(tensor x, tensor y, tensor yb, tensor g, tensor b, tensor xo, tensor h, int eps_bits, int rows)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(x, 1), C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    if (N <= 0) return;
    LANE_PATTERNS
    PAIR_PATTERNS
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n) {
        float64 a0 = 0.f, a1 = 0.f;
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            const int5 c0 = {k, n, 0, 0, 0}, c1 = {k + 64, n, 0, 0, 0};
            float128 d = LD_RESIDUAL(k, n, y, rows);
            const float64 u = v_f32_ld_tnsr_b(c0, x) + (d.v1 + v_f32_ld_tnsr_b(((int5){k, 0, 0, 0, 0}), yb));
            const float64 w = v_f32_ld_tnsr_b(c1, x) + (d.v2 + v_f32_ld_tnsr_b(((int5){k + 64, 0, 0, 0, 0}), yb));
            v_f32_st_tnsr(c0, xo, u);
            v_f32_st_tnsr(c1, xo, w);
            X[k >> 6] = u; X[(k >> 6) + 1] = w;
            a0 = a0 + u; a1 = a1 + w;
        }
        const float64 mean = REDUCE_ADD(a0 + a1) * invc;
        a0 = 0.f; a1 = 0.f;
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 2;
            const float64 u = X[k] - mean, w = X[k + 1] - mean;
            X[k] = u; X[k + 1] = w;
            a0 = a0 + u * u; a1 = a1 + w * w;
        }
        const float64 var = REDUCE_ADD(a0 + a1) * invc + eps;
        // one Newton step on the table's reciprocal root
        const float64 q = v_rsqrt_f32(var);
        const float64 s = q * (1.5f - 0.5f * var * q * q);
#pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            const int5 w0 = {k, 0, 0, 0, 0}, w1 = {k + 64, 0, 0, 0, 0};
            float128 o;
            o.v1 = X[k >> 6] * s * v_f32_ld_tnsr_b(w0, g) + v_f32_ld_tnsr_b(w0, b);
            o.v2 = X[(k >> 6) + 1] * s * v_f32_ld_tnsr_b(w1, g) + v_f32_ld_tnsr_b(w1, b);
            ST_PARTS(((int5){k, n, 0, 0, 0}), h, N, o)
        }
    }
}
