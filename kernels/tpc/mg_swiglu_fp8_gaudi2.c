// gaudium_mg_swiglu_fp8: Muse Glimmer SwiGLU with an FP8-143 output for the FP8 down_proj of the
// Direct-SCAL engine. The FP8 gate and up projections leave static power-of-two factors: the gate is
// rescaled by gs before silu, and the BF16 product is scaled by cs (cast scale over the up factor) and
// rounded to FP8 (RNE, clipped to +-240). Zero SFU LUTs (see mg_sigmoid.h).
//   act = bf16( f32(bf16(g * sigmoid(g))) * f32(up) ),  g = gs * f32(gate),  out = fp8( act * cs )
// in0 gate bf16 {I, T}, in1 up bf16 {I, T}, in2 sc f32 {64}, out0 out fp8 {I, T}.
// I is a multiple of 256 (19968 = 78 * 256). index space {I / 256, T}. scalars: gidx, cidx.
// The gate factor is applied in BF16: a power of two there is the same exact product as in F32.
// Points are taken two at a time, four 128-channel sigmoid chains that overlap (see mg_sigmoid.h).
#include "mg_sigmoid.h"
#define SWI_LD(i_) const int5 c##i_ = {(b + i_ / 2) * 256 + 128 * (i_ % 2), t, 0, 0, 0}; \
    const bfloat128 g##i_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(c##i_, gate), gs_v); \
    const bfloat128 u##i_ = v_bf16_ld_tnsr_b(c##i_, up);
#define SWI_ACT(i_) const float128 a##i_ = mg_silu(g##i_); \
    const float128 w##i_ = v_convert_bf16_to_f32_all_b(u##i_); \
    const bfloat128 o##i_ = v_bf16_mul_b(v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(a##i_, w##i_.v1, w##i_.v2)), cs_v);
#define SWI_ST(i_, j_) { bfloat256 q; q.v1 = o##i_; q.v2 = o##j_; \
    v_f8_st_tnsr(c##i_, out, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }

void main(tensor gate, tensor up, tensor sc, tensor out, int gidx, int cidx)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 gc_ = {gidx, 0, 0, 0, 0};
    const int5 cc_ = {cidx, 0, 0, 0, 0};
    const float gs = s_f32_ld_g(gen_addr(gc_, sc));
    const float cs = s_f32_ld_g(gen_addr(cc_, sc));
    float128 cs_pair; cs_pair.v1 = cs; cs_pair.v2 = cs;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);
    float128 gs_pair; gs_pair.v1 = gs; gs_pair.v2 = gs;
    const bfloat128 gs_v = v_convert_f32_to_bf16_all_b(gs_pair);
    const int b1 = idx[0] + isz[0];
    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        int b = idx[0];
        for (; b + 2 <= b1; b += 2) {
            SWI_LD(0) SWI_LD(1) SWI_LD(2) SWI_LD(3)
            SWI_ACT(0) SWI_ACT(1) SWI_ACT(2) SWI_ACT(3)
            SWI_ST(0, 1) SWI_ST(2, 3)
        }
        for (; b < b1; ++b) {
            SWI_LD(0) SWI_LD(1)
            SWI_ACT(0) SWI_ACT(1)
            SWI_ST(0, 1)
        }
    }
}
