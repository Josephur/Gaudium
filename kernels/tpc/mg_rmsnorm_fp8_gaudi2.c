// gaudium_mg_rmsnorm_fp8: Muse Glimmer centered (1 + w) layer RMSNorm with an FP8-143 output for the
// FP8 dense projections of the Direct-SCAL engine. The BF16 row is the one mg_rmsnorm writes, then
// scaled by the layer's static power-of-two cast scale and rounded to FP8 (RNE, clipped to +-240):
//   y = fp8( bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) * (1 + f32(w)) ) * cs ),  cs = sc[sidx]
// in0 x bf16 {C, T}, in1 w bf16 {C}, in2 sc f32 {64} (the layer's scale slot), out0 y fp8 {C, T}.
// C is a multiple of 256 (6656 = 26 * 256). index space {T}. scalars: eps_bits, sidx.
#include "mg_norm.h"
#define NORM_Q(i_) v_bf16_mul_b(v_convert_f32_to_bf16_all_b(n##i_), cs_v)

void main(tensor x, tensor w, tensor sc, tensor y, int eps_bits, int sidx)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    MG_NORM_PATTERNS
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    const int5 sc_c = {sidx, 0, 0, 0, 0};
    const float cs = s_f32_ld_g(gen_addr(sc_c, sc));
    float128 cs_pair; cs_pair.v1 = cs; cs_pair.v2 = cs;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        MG_NORM_SCALE(s, x, p, C, eps, invc)
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            MG_NORM_LD(0, x, w) MG_NORM_LD(1, x, w) MG_NORM_LD(2, x, w) MG_NORM_LD(3, x, w)
            MG_NORM_N(0, s, 1.0f) MG_NORM_N(1, s, 1.0f) MG_NORM_N(2, s, 1.0f) MG_NORM_N(3, s, 1.0f)
            bfloat256 q0, q1;
            q0.v1 = NORM_Q(0); q0.v2 = NORM_Q(1); q1.v1 = NORM_Q(2); q1.v2 = NORM_Q(3);
            v_f8_st_tnsr(c0, y, convert_bfloat256_to_minifloat256(q0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr(c2, y, convert_bfloat256_to_minifloat256(q1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        for (; k < C; k += 256) {
            bfloat256 q0;
            { MG_NORM_LD(0, x, w) MG_NORM_N(0, s, 1.0f) q0.v1 = NORM_Q(0); }
            { MG_NORM_LD(1, x, w) MG_NORM_N(1, s, 1.0f) q0.v2 = NORM_Q(1); }
            const int5 c = {k, p, 0, 0, 0};
            v_f8_st_tnsr(c, y, convert_bfloat256_to_minifloat256(q0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
