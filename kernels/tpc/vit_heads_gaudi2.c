// vit_heads: one projection of a vision encoder layer (queries, keys or values) split into heads, one dense matrix a head.
// The projection's weight rows are laid out so that a head owns 128 output channels: lane 2 i holds the first element of the
// rotation pair i, lane 2 i + 1 the second, unused lanes are zero.
//  in0 y bf16 {128 H, N}   in1 b f32 {128 H}: the bias in the lane order of converted vectors
//  in2 cs f32 {128, N}: the cosines of the 64 rotation pairs of a patch, then their sines (cosine 1, sine 0 where unused)
//  out0 o bf16 {128, N, H}
//  scalars: scale (f32 bits), rows: 1 = row r of every 128 rows is written at the lane its key has in the weights of
//  vit_softmax (2 r below 64, 2 (r - 64) + 1 above), 0 = in place.   index space {N}
#include "vit_common.h"
void main(tensor y, tensor b, tensor cs, tensor o, int scale_bits, int rows)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H = get_dim_size(o, 2);
    const float scale = *(float*)&scale_bits;
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n) {
        const int l = n & 127;
        const int dst = rows ? (n - l) + (l < 64 ? 2 * l : 2 * l - 127) : n;
        const float64 c = v_f32_ld_tnsr_b(((int5){0, n, 0, 0, 0}), cs) * scale;
        const float64 s = v_f32_ld_tnsr_b(((int5){64, n, 0, 0, 0}), cs) * scale;
        for (int h = 0; h < H; ++h) {
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){128 * h, n, 0, 0, 0}), y));
            const float64 p = a.v1 + v_f32_ld_tnsr_b(((int5){128 * h, 0, 0, 0, 0}), b);
            const float64 q = a.v2 + v_f32_ld_tnsr_b(((int5){128 * h + 64, 0, 0, 0, 0}), b);
            float128 r;
            r.v1 = p * c - q * s;
            r.v2 = q * c + p * s;
            v_bf16_st_tnsr(((int5){0, dst, h, 0, 0}), o, v_convert_f32_to_bf16_all_b(r));
        }
    }
}
