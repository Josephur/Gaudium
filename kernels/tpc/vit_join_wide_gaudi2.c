// vit_join_wide: vit_join of the heads' outputs as f32, rounded to bf16 (nearest even).
//  in0 a f32 {128, N, H}   out0 o bf16 {128 H, N}.   index space {N}
//  -DCLIP: a is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind it. scalar: at
#include "wh256.h"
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
    const uchar256 _l = (read_lane_id_1b_b() >> 2) & 15, _l8 = _l & 7;
    const uchar256 GROUP = wh_shuf_enc((_l & 8) | ((_l8 & 3) << 1) | (_l8 >> 2)), P4 = wh_xor_pat(_l, 4), P8 = wh_xor_pat(_l, 8);
    const int64 ln = (int64)read_lane_id_4b_b(), ODD = v_i32_and_b(v_i32_xor_b(v_i32_shr_b(ln, 2), v_i32_shr_b(ln, 3)), 1);
    CLIP_BOUNDS(a, at)
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n)
    for (int h = 0; h < H; ++h) {
        const float64 x = v_f32_ld_tnsr_b(((int5){0, n, h, 0, 0}), a), y = v_f32_ld_tnsr_b(((int5){64, n, h, 0, 0}), a);
        float128 w;
        WH_DEINTERLEAVE_PAIR(x, y, w.v1, w.v2, GROUP, P4, P8, ODD);
        w.v1 = CLIP_TO(a, w.v1); w.v2 = CLIP_TO(a, w.v2);
        v_bf16_st_tnsr(((int5){128 * h, n, 0, 0, 0}), o, v_convert_f32_to_bf16_all_b(w));
    }
}
