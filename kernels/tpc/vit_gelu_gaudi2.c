// vit_gelu: the activation between two projections, with the first one's bias:   o = bf16(gelu(y + b))
//  in0 y bf16 {F, N}   in1 b f32 {F} in the lane order of converted vectors   out0 o bf16 {F, N}.   F a multiple of 128
//  scalar: tanh_form: 0 = x Phi(x), 1 = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).   index space {F / 128, N}
// Both forms are written so that the tail below zero keeps its relative precision.
#include "vit_common.h"
// x Phi(x): with E = erfc(|x| / sqrt 2) (Abramowitz and Stegun 7.1.26), Phi(-|x|) = E / 2
#define GELU_ERF(x_) ({ float64 _x = (x_); float64 _u = v_f32_abs_b(_x, 0, 0, 1, 0) * 0.70710678118654752f; \
    float64 _t = RECIP(_u * 0.3275911f + 1.0f); \
    float64 _e = _t * 1.061405429f - 1.453152027f; _e = _e * _t + 1.421413741f; _e = _e * _t - 0.284496736f; \
    _e = (_e * _t + 0.254829592f) * _t * EXPD(_u * _u * -1.0f) * 0.5f; \
    _x * v_f32_sel_geq_f32_b(_x, 0.0f, 1.0f - _e, _e, 0, 0, 1, 0); })
#define GELU_TANH(x_) ({ float64 _x = (x_); float64 _y = (_x + _x * _x * _x * 0.044715f) * 0.7978845608028654f; \
    float64 _t = EXPD(v_f32_abs_b(_y, 0, 0, 1, 0) * -2.0f); float64 _q = RECIP(_t + 1.0f); \
    _x * v_f32_sel_geq_f32_b(_y, 0.0f, _q, _t * _q, 0, 0, 1, 0); })
void main(tensor y, tensor b, tensor o, int tanh_form)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#define ROWS(GELU) \
    for (int f = idx[0] * 128; f < (idx[0] + isz[0]) * 128; f += 128) { \
        const float64 b0 = v_f32_ld_tnsr_b(((int5){f, 0, 0, 0, 0}), b), b1 = v_f32_ld_tnsr_b(((int5){f + 64, 0, 0, 0, 0}), b); \
        for (int n = idx[1]; n < idx[1] + isz[1]; ++n) { \
            const int5 c = {f, n, 0, 0, 0}; \
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, y)); \
            float128 r; r.v1 = GELU(a.v1 + b0); r.v2 = GELU(a.v2 + b1); \
            v_bf16_st_tnsr(c, o, v_convert_f32_to_bf16_all_b(r)); \
        } \
    }
    if (tanh_form) { ROWS(GELU_TANH) } else { ROWS(GELU_ERF) }
}
