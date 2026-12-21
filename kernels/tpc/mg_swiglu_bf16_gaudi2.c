// gaudium_mg_swiglu_bf16: Muse Glimmer SwiGLU activation in BF16 (silu(gate) * up).
//   out = bf16( f32(bf16(g * sigmoid(g))) * f32(up) )
// Zero SFU LUTs (see mg_sigmoid.h).
// in0 gate bf16 {I, T}, in1 up bf16 {I, T}, out0 out bf16 {I, T}.
// I is a multiple of 128 (19968 = 156 * 128). index space {I / 128, T}.
// Blocks are taken four at a time: one block is a single long dependent chain, so the chains of
// neighbouring blocks overlap instead of running back to back. Loads come first and stores last.
#include "mg_sigmoid.h"
#define SWI_LD(i_) const int5 c##i_ = {(b + i_) * 128, t, 0, 0, 0}; \
    const bfloat128 g##i_ = v_bf16_ld_tnsr_b(c##i_, gate); \
    const bfloat128 u##i_ = v_bf16_ld_tnsr_b(c##i_, up);
#define SWI_ACT(i_) const float128 a##i_ = mg_silu(g##i_); \
    const float128 w##i_ = v_convert_bf16_to_f32_all_b(u##i_); \
    const float128 o##i_ = v_f32_mul_x2_b(a##i_, w##i_.v1, w##i_.v2);
#define SWI_ST(i_) v_bf16_st_tnsr(c##i_, out, v_convert_f32_to_bf16_all_b(o##i_));

void main(tensor gate, tensor up, tensor out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int b1 = idx[0] + isz[0];
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        int b = idx[0];
        for (; b + 4 <= b1; b += 4) {
            SWI_LD(0) SWI_LD(1) SWI_LD(2) SWI_LD(3)
            SWI_ACT(0) SWI_ACT(1) SWI_ACT(2) SWI_ACT(3)
            SWI_ST(0) SWI_ST(1) SWI_ST(2) SWI_ST(3)
        }
        for (; b + 2 <= b1; b += 2) {
            SWI_LD(0) SWI_LD(1)
            SWI_ACT(0) SWI_ACT(1)
            SWI_ST(0) SWI_ST(1)
        }
        for (; b < b1; ++b) {
            SWI_LD(0)
            SWI_ACT(0)
            SWI_ST(0)
        }
    }
}
