// vit_heads: one projection of a vision encoder layer (queries, keys or values) split into heads, one dense matrix a head.
// The projection's weight rows are laid out so that a head owns 128 output channels: lane 2 i holds the first element of the
// rotation pair i, lane 2 i + 1 the second, unused lanes are zero.
//  in0 y f32 {128 H, 2 N}: the results of the rows' two parts   in1 b f32 {128 H}: the bias in the lane order of converted vectors
//  in2 cs f32 {128, N}: the cosines of the 64 rotation pairs of a patch, then their sines (cosine 1, sine 0 where unused)
//  out0 o bf16 {384, N, H} for queries and keys, {128, N, H} for values (ST_HEAD in vit_parts.h)
//  scalars: scale (f32 bits), part: 0 = queries, 1 = keys, 2 = values.   index space {N}
#include "vit_parts.h"
void main(tensor y, tensor b, tensor cs, tensor o, int scale_bits, int part)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(o, 1), H = get_dim_size(o, 2);
    const float scale = *(float*)&scale_bits;
    PAIR_PATTERNS
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n) {
        const float64 c = v_f32_ld_tnsr_b(((int5){0, n, 0, 0, 0}), cs) * scale;
        const float64 s = v_f32_ld_tnsr_b(((int5){64, n, 0, 0, 0}), cs) * scale;
#pragma unroll 4
        for (int h = 0; h < H; ++h) {
            // Sum corresponding channels before permuting the pair once.
            const int5 lo = {128 * h, n, 0, 0, 0}, hi = {128 * h + 64, n, 0, 0, 0};
            const int5 rest = {0, N, 0, 0, 0};
            const float64 first = v_f32_ld_tnsr_b(lo, y) + v_f32_ld_tnsr_b(lo + rest, y);
            const float64 second = v_f32_ld_tnsr_b(hi, y) + v_f32_ld_tnsr_b(hi + rest, y);
            float128 a;
            WH_DEINTERLEAVE_PAIR(first, second, a.v1, a.v2, PAIR_G, PAIR_4, PAIR_8, PAIR_ODD);
            const float64 p = a.v1 + v_f32_ld_tnsr_b(((int5){128 * h, 0, 0, 0, 0}), b);
            const float64 q = a.v2 + v_f32_ld_tnsr_b(((int5){128 * h + 64, 0, 0, 0, 0}), b);
            float128 r;
            r.v1 = p * c - q * s;
            r.v2 = q * c + p * s;
            ST_HEAD(n, h, o, part, r)
        }
    }
}
