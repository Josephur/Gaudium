// vit_gated_silu: SwiGLU activation between two projections:   o = silu(g) u,   silu(x) = x / (1 + exp(-x))
//  in0 g, in1 u f32 {F, 2 N}: the results of a row's two parts   out0 o bf16 {F, 2 N}: hi, then lo (vit_parts.h).
//  F a multiple of 128.   index space {F / 128, N}
#include "vit_common.h"
#include "vit_parts.h"
#define SILU(x_) ({ float64 _x = (x_); float64 _t = EXPD(v_f32_abs_b(_x, 0, 0, 1, 0) * -1.0f); \
    float64 _q = RECIP(_t + 1.0f); \
    _x * v_f32_sel_geq_f32_b(_x, 0.0f, _q, _t * _q, 0, 0, 1, 0); })
void main(tensor g, tensor u, tensor o)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(g, 1) >> 1;
    if (N <= 0) return;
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
        r.v1 = SILU(a.v1) * b.v1;
        r.v2 = SILU(a.v2) * b.v2;
        ST_LINEAR_PARTS(c, o, rest, r)
    }
}
