// vit_normheads: one projection of a vision encoder layer (queries, keys or values) split into heads like vit_heads, for layers
// that norm every head's row:   o = rot(y / sqrt(mean(y^2) + eps) w), the mean over the head's elements
//  in0 y f32 {128 H, 2 N}: the results of the rows' two parts   in1 w f32 {128}: the norm's weight, one for all heads, in the lane order of converted vectors
//  in2 cs f32 {128, N}: the cosines of the 64 rotation pairs of a patch, then their sines (cosine 1, sine 0 where unused)
//  out0 o bf16 {384, N, H} for queries and keys, {128, N, H} for values (ST_HEAD in vit_parts.h)
//  Unused lanes of y are zero. scalars: inv (f32 bits): 1 / the elements of a head, eps (f32 bits), part: as in vit_heads.
//  -DCLIP: y is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind cs. scalar: at, the last
//  index space {N}
#include "vit_common.h"
#include "vit_parts.h"
#include "clip_bounds.h"
#ifdef CLIP
void main(tensor y, tensor w, tensor cs, tensor bounds, tensor o, int inv_bits, int eps_bits, int part, int at)
#else
void main(tensor y, tensor w, tensor cs, tensor o, int inv_bits, int eps_bits, int part)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(o, 1), H = get_dim_size(o, 2);
    const float inv = *(float*)&inv_bits, eps = *(float*)&eps_bits;
    const float64 w0 = v_f32_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), w), w1 = v_f32_ld_tnsr_b(((int5){64, 0, 0, 0, 0}), w);
    LANE_PATTERNS
    PAIR_PATTERNS
    CLIP_BOUNDS(y, at)
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n) {
        const float64 c = v_f32_ld_tnsr_b(((int5){0, n, 0, 0, 0}), cs);
        const float64 s = v_f32_ld_tnsr_b(((int5){64, n, 0, 0, 0}), cs);
        for (int h = 0; h < H; ++h) {
            float128 a = LD_SUM(((int5){128 * h, n, 0, 0, 0}), y, N);
            a.v1 = CLIP_TO(y, a.v1); a.v2 = CLIP_TO(y, a.v2);
            const float64 g = RSQRT(REDUCE_ADD(a.v1 * a.v1 + a.v2 * a.v2) * inv + eps);
            const float64 p = a.v1 * g * w0, q = a.v2 * g * w1;
            float128 r;
            r.v1 = p * c - q * s;
            r.v2 = q * c + p * s;
            ST_HEAD(n, h, o, part, r)
        }
    }
}
