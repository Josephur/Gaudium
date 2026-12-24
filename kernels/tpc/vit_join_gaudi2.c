// vit_join: the heads' outputs side by side again.   in0 a bf16 {128, N, H}   out0 o bf16 {128 H, N}.   index space {N}
//  -DCLIP: a is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind it. scalar: at
#include "clip_bounds.h"
#ifdef CLIP
void main(tensor a, tensor bounds, tensor o, int at)
#else
void main(tensor a, tensor o)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H = get_dim_size(a, 2);
    CLIP_BOUNDS(a, at)
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n)
    for (int h = 0; h < H; ++h) {
        const bfloat128 v = v_bf16_ld_tnsr_b(((int5){0, n, h, 0, 0}), a);
#ifdef CLIP
        float128 w = v_convert_bf16_to_f32_all_b(v);
        w.v1 = CLIP_TO(a, w.v1); w.v2 = CLIP_TO(a, w.v2);
        v_bf16_st_tnsr(((int5){128 * h, n, 0, 0, 0}), o, v_convert_f32_to_bf16_all_b(w));
#else
        v_bf16_st_tnsr(((int5){128 * h, n, 0, 0, 0}), o, v);
#endif
    }
}
