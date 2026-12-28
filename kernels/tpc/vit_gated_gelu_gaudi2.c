// vit_gated_gelu: the gated activation between two projections:   o = gelu_tanh(g) u,   gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
//  in0 g, in1 u f32 {F, 2 N}: the results of a row's two parts   out0 o bf16 {F, 2 N}: hi, then lo (vit_parts.h).
//    F a multiple of 128.   index space {F / 128, N}
//  -DCLIP: g, u and o are held inside the pairs at, at + 1 and at + 2 of the table bounds f32 {64} (clip_bounds.h), read behind u.
//  scalar: at
#include "vit_common.h"
#include "vit_parts.h"
#include "clip_bounds.h"
#ifdef CLIP
void main(tensor g, tensor u, tensor bounds, tensor o, int at)
#else
void main(tensor g, tensor u, tensor o)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(g, 1) >> 1;
    if (N <= 0) return;
    CLIP_BOUNDS(g, at)
    CLIP_BOUNDS(u, at + 1)
    CLIP_BOUNDS(o, at + 2)
    for (int f = idx[0] * 128; f < (idx[0] + isz[0]) * 128; f += 128)
    for (int n = idx[1]; n < idx[1] + isz[1]; ++n) {
        const int5 c = {f, n, 0, 0, 0};
        const int5 d = {f + 64, n, 0, 0, 0}, rest = {0, N, 0, 0, 0};
        float128 a, b;
        a.v1 = v_f32_ld_tnsr_b(c, g) + v_f32_ld_tnsr_b(c + rest, g);
        a.v2 = v_f32_ld_tnsr_b(d, g) + v_f32_ld_tnsr_b(d + rest, g);
        b.v1 = v_f32_ld_tnsr_b(c, u) + v_f32_ld_tnsr_b(c + rest, u);
        b.v2 = v_f32_ld_tnsr_b(d, u) + v_f32_ld_tnsr_b(d + rest, u);
        float128 r;
        r.v1 = GELU_TANH(CLIP_TO(g, a.v1)) * CLIP_TO(u, b.v1);
        r.v2 = GELU_TANH(CLIP_TO(g, a.v2)) * CLIP_TO(u, b.v2);
        r.v1 = CLIP_TO(o, r.v1); r.v2 = CLIP_TO(o, r.v2);
        ST_LINEAR_PARTS(c, o, rest, r)
    }
}
