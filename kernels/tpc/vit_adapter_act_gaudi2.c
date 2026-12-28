// vit_adapter_act: adapter activation/cast between dense projections: o = act(y + b)
//  in0 y f32 {F, all}   in1 b f32 {F} in lane order   out0 o bf16 {F, all}
//  scalars: rows: N for two-part {F, 2N} or 0 for single-part {F, N};
//           mode: 0 = identity cast (f32 -> bf16), 1 = GELU_TANH, 2 = GELU_ERF.
//  F a multiple of 128.   index space {F / 128, N}
#include "vit_common.h"
#include "vit_parts.h"
#define IDENT(x_) (x_)
void main(tensor y, tensor b, tensor o, int rows, int mode)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    PAIR_PATTERNS
#define RUN_ACT(FN) \
    for (int f = idx[0] * 128; f < (idx[0] + isz[0]) * 128; f += 128) { \
        const float64 b0 = v_f32_ld_tnsr_b(((int5){f, 0, 0, 0, 0}), b), b1 = v_f32_ld_tnsr_b(((int5){f + 64, 0, 0, 0, 0}), b); \
        for (int n = idx[1]; n < idx[1] + isz[1]; ++n) { \
            const int5 c = {f, n, 0, 0, 0}; \
            const float128 a = LD_SUM(c, y, rows); \
            float128 r; r.v1 = FN(a.v1 + b0); r.v2 = FN(a.v2 + b1); \
            ST_PARTS(c, o, rows, r) \
        } \
    }
    if (mode == 0) { RUN_ACT(IDENT) } else if (mode == 1) { RUN_ACT(GELU_TANH) } else { RUN_ACT(GELU_ERF) }
}
