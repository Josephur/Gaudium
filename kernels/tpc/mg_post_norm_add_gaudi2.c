// gaudium_mg_post_norm_add: Muse Glimmer centered post-sublayer RMSNorm + residual add.
// Exact modeling_muse_glimmer.py rounding:
//   n = bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) * (1.0 + f32(w)) )
//   y = bf16( f32(res) + f32(n) )
// in0 x bf16 {C, T}, in1 w bf16 {C}, in2 res bf16 {C, T}, out0 y bf16 {C, T}.
// C is a multiple of 128 (6656 = 52 * 128). index space {T}. scalar: eps_bits (post_norm_eps = 1e-8).
#include "mg_norm.h"
#define ADD_LD(i_) const bfloat128 rb##i_ = v_bf16_ld_tnsr_b(c##i_, res);
#define ADD_ACT(i_) const float128 nb##i_ = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(n##i_)); \
    const float128 o##i_ = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(rb##i_), nb##i_.v1, nb##i_.v2);
#define ADD_ST(i_) v_bf16_st_tnsr(c##i_, y, v_convert_f32_to_bf16_all_b(o##i_));

void main(tensor x, tensor w, tensor res, tensor y, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    MG_NORM_PATTERNS
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        MG_NORM_SCALE(s, x, p, C, eps, invc)
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            MG_NORM_LD(0, x, w) MG_NORM_LD(1, x, w) MG_NORM_LD(2, x, w) MG_NORM_LD(3, x, w)
            ADD_LD(0) ADD_LD(1) ADD_LD(2) ADD_LD(3)
            MG_NORM_N(0, s, 1.0f) MG_NORM_N(1, s, 1.0f) MG_NORM_N(2, s, 1.0f) MG_NORM_N(3, s, 1.0f)
            ADD_ACT(0) ADD_ACT(1) ADD_ACT(2) ADD_ACT(3)
            ADD_ST(0) ADD_ST(1) ADD_ST(2) ADD_ST(3)
        }
        for (; k < C; k += 128) {
            MG_NORM_LD(0, x, w)
            ADD_LD(0)
            MG_NORM_N(0, s, 1.0f)
            ADD_ACT(0)
            ADD_ST(0)
        }
    }
}
