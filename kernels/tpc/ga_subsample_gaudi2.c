// ga_subsample: a stage of the Gemma 4 audio encoder's subsampling, a 3 x 3 convolution with a step of two and one position of zeros
// in front of both axes (a frame, and a bin of it). Tap (a, b) of output (t, f) is input (2 t - 1 + a, 2 f - 1 + b), zero outside x.
//  as built: the first stage whole, on one input channel. The convolution, the LayerNorm over its channels and the ReLU, rounded
//  behind the convolution and behind the ReLU (ga_lnrelu's arithmetic).
//   in0 x bf16 {F, T}   in1 w f32 {128, 9}: column 3 a + b = that tap of every channel   in2 g f32 {128}: the norm's weight
//   out0 y bf16 {128, F', T'}.   scalar: eps (f32 bits).   w and g in the lane order of converted bf16 vectors
//  -DTAPS: the second stage's inputs side by side, for a matrix product
//   in0 x bf16 {128, F, T}   out0 y bf16 {128 * 9, F', T'}: block 3 a + b = that tap's channels
//  index space {F', T'}
#include "vit_common.h"
#ifdef TAPS
void main(tensor x, tensor y)
#else
void main(tensor x, tensor w, tensor g, tensor y, int eps_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef TAPS
    const int F = get_dim_size(x, 1), T = get_dim_size(x, 2);
    const bfloat128 none = 0;
#else
    const int F = get_dim_size(x, 0), T = get_dim_size(x, 1);
    const float eps = *(float*)&eps_bits, invc = 1.0f / 128.0f;
    LANE_PATTERNS
    float128 W[9];
#pragma unroll(9)
    for (int i = 0; i < 9; ++i) {
        W[i].v1 = v_f32_ld_tnsr_b(((int5){0, i, 0, 0, 0}), w);
        W[i].v2 = v_f32_ld_tnsr_b(((int5){64, i, 0, 0, 0}), w);
    }
    const float64 g1 = v_f32_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), g), g2 = v_f32_ld_tnsr_b(((int5){64, 0, 0, 0, 0}), g), zero = 0.f;
#endif
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t)
    for (int f = idx[0]; f < idx[0] + isz[0]; ++f) {
#ifndef TAPS
        float64 a1 = 0.f, a2 = 0.f;
#endif
#pragma unroll(3)
        for (int a = 0; a < 3; ++a)
#pragma unroll(3)
        for (int b = 0; b < 3; ++b) {
            const int i = 2 * t - 1 + a, j = 2 * f - 1 + b;
            const bool in = i >= 0 && i < T && j >= 0 && j < F;
#ifdef TAPS
            bfloat128 v = none;
            if (in) v = v_bf16_ld_tnsr_b(((int5){0, j, i, 0, 0}), x);
            v_bf16_st_tnsr(((int5){128 * (3 * a + b), f, t, 0, 0}), y, v);
#else
            if (in) {
                const float64 v = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(((int5){j, i, 0, 0, 0}), x)));
                a1 = a1 + W[3 * a + b].v1 * v; a2 = a2 + W[3 * a + b].v2 * v;
            }
#endif
        }
#ifndef TAPS
        float128 o; o.v1 = a1; o.v2 = a2;
        o = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o));
        const float64 mean = REDUCE_ADD(o.v1 + o.v2) * invc;
        const float64 d1 = o.v1 - mean, d2 = o.v2 - mean;
        const float64 s = v_rsqrt_f32(REDUCE_ADD(d1 * d1 + d2 * d2) * invc + eps), shift = mean * s * -1.0f;
        o.v1 = v_f32_max_b((o.v1 * s + shift) * g1, zero); o.v2 = v_f32_max_b((o.v2 * s + shift) * g2, zero);
        v_bf16_st_tnsr(((int5){0, f, t, 0, 0}), y, v_convert_f32_to_bf16_all_b(o));
#endif
    }
}
