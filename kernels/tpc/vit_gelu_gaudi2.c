// vit_gelu: the activation between two projections, with the first one's bias:   o = gelu(y + b)
//  in0 y f32 {F, 2 N}: the results of a row's two parts   in1 b f32 {F} in the lane order of converted vectors   F a multiple of 128
//  out0 o bf16 {F, 2 N}: hi, then lo (vit_parts.h)
//  scalars: rows: N, or 0 where y and o have one part, {F, N}; tanh_form: 0 = x Phi(x), 1 = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).   index space {F / 128, N}
#include "vit_common.h"
#include "vit_parts.h"
void main(tensor y, tensor b, tensor o, int rows, int tanh_form)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    PAIR_PATTERNS
#define ROWS(GELU) \
    for (int f = idx[0] * 128; f < (idx[0] + isz[0]) * 128; f += 128) { \
        const float64 b0 = v_f32_ld_tnsr_b(((int5){f, 0, 0, 0, 0}), b), b1 = v_f32_ld_tnsr_b(((int5){f + 64, 0, 0, 0, 0}), b); \
        for (int n = idx[1]; n < idx[1] + isz[1]; ++n) { \
            const int5 c = {f, n, 0, 0, 0}; \
            const float128 a = LD_SUM(c, y, rows); \
            float128 r; r.v1 = GELU(a.v1 + b0); r.v2 = GELU(a.v2 + b1); \
            ST_PARTS(c, o, rows, r) \
        } \
    }
    if (tanh_form) { ROWS(GELU_TANH) } else { ROWS(GELU_ERF) }
}
