// gaudium_mg_rmsnorm: Muse Glimmer RMSNorm (centered (1+w) for layer norms when plus1=1;
// plain w for final norm when plus1=0).
//   y = bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) * (plus1 ? (1 + f32(w)) : f32(w)) )
// in0 x bf16 {C, T}, in1 w bf16 {C}, out0 y bf16 {C, T}.
// C is a multiple of 128 (6656 = 52 * 128). index space {T}. scalars: eps_bits, plus1.
#include "mg_norm.h"
#define NORM_ST(i_) v_bf16_st_tnsr(c##i_, y, v_convert_f32_to_bf16_all_b(n##i_));

void main(tensor x, tensor w, tensor y, int eps_bits, int plus1)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    MG_NORM_PATTERNS
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    const float64 bias = plus1 ? (float64)1.0f : (float64)0.0f;

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        MG_NORM_SCALE(s, x, p, C, eps, invc)
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            MG_NORM_LD(0, x, w) MG_NORM_LD(1, x, w) MG_NORM_LD(2, x, w) MG_NORM_LD(3, x, w)
            MG_NORM_N(0, s, bias) MG_NORM_N(1, s, bias) MG_NORM_N(2, s, bias) MG_NORM_N(3, s, bias)
            NORM_ST(0) NORM_ST(1) NORM_ST(2) NORM_ST(3)
        }
        for (; k < C; k += 128) {
            MG_NORM_LD(0, x, w)
            MG_NORM_N(0, s, bias)
            NORM_ST(0)
        }
    }
}
