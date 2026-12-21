// gaudium_mg_attn_gate_f32: Muse Glimmer attention output un-grouping + sigmoid(gate_proj) gating
// directly from deinterleaved F32 online-softmax accumulator (0..63 = even, 64..127 = odd).
// Zero SFU LUTs (see mg_sigmoid.h).
// in0 ao f32 {128, 16*T, 2}, in1 gate bf16 {4096, T}, out0 out bf16 {4096, T}.
// index space {32, T}. scalar: T.
// Heads are taken four at a time so that their sigmoid chains overlap (see mg_sigmoid.h).
#include "mg_sigmoid.h"
#define GATE_LD(i_) const int5 c##i_ = {(h + i_) * 128, t, 0, 0, 0}; \
    const int5 e##i_ = {0, ((h + i_) & 15) * T + t, (h + i_) >> 4, 0, 0}; \
    const int5 d##i_ = {64, ((h + i_) & 15) * T + t, (h + i_) >> 4, 0, 0}; \
    float128 a##i_; a##i_.v1 = v_f32_ld_tnsr_b(e##i_, ao); a##i_.v2 = v_f32_ld_tnsr_b(d##i_, ao); \
    const bfloat128 g##i_ = v_bf16_ld_tnsr_b(c##i_, gate);
#define GATE_ACT(i_) const float128 s##i_ = mg_gate(g##i_); \
    const float128 o##i_ = v_f32_mul_x2_b(a##i_, s##i_.v1, s##i_.v2);
#define GATE_ST(i_) v_bf16_st_tnsr(c##i_, out, v_convert_f32_to_bf16_all_b(o##i_));

void main(tensor ao, tensor gate, tensor out, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int h1 = idx[0] + isz[0];
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        int h = idx[0];
        for (; h + 4 <= h1; h += 4) {
            GATE_LD(0) GATE_LD(1) GATE_LD(2) GATE_LD(3)
            GATE_ACT(0) GATE_ACT(1) GATE_ACT(2) GATE_ACT(3)
            GATE_ST(0) GATE_ST(1) GATE_ST(2) GATE_ST(3)
        }
        for (; h + 2 <= h1; h += 2) {
            GATE_LD(0) GATE_LD(1)
            GATE_ACT(0) GATE_ACT(1)
            GATE_ST(0) GATE_ST(1)
        }
        for (; h < h1; ++h) {
            GATE_LD(0)
            GATE_ACT(0)
            GATE_ST(0)
        }
    }
}
