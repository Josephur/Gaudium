// gaudium_mg_rmsnorm: Muse Glimmer RMSNorm (centered (1+w) for layer norms when plus1=1;
// plain w for final norm when plus1=0).
//   y = bf16( f32(x) * rsqrt(mean(f32(x)^2) + eps) * (plus1 ? (1 + f32(w)) : f32(w)) )
// in0 x bf16 {C, T}, in1 w bf16 {C}, out0 y bf16 {C, T}.
// C is a multiple of 128 (6656 = 52 * 128). index space {T}. scalars: eps_bits, plus1.
#include "mg_norm.h"
#define NORM_ST(i_) v_bf16_st_tnsr(c##i_, y, v_convert_f32_to_bf16_all_b(n##i_));

#ifdef WRITE_FP8
void main(tensor x, tensor w, tensor y, tensor y_fp8, int eps_bits, int plus1, int cs_bits)
#else
void main(tensor x, tensor w, tensor y, int eps_bits, int plus1)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    MG_NORM_PATTERNS
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    const float64 bias = plus1 ? (float64)1.0f : (float64)0.0f;
#ifdef WRITE_FP8
    const bfloat128 cs_v = (bfloat128)(short128)(short)((unsigned)cs_bits >> 16);
#endif

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        MG_NORM_SCALE(s, x, p, C, eps, invc)
        int k = 0;
        for (; k + 512 <= C; k += 512) {
            MG_NORM_LD(0, x, w) MG_NORM_LD(1, x, w) MG_NORM_LD(2, x, w) MG_NORM_LD(3, x, w)
            MG_NORM_N(0, s, bias) MG_NORM_N(1, s, bias) MG_NORM_N(2, s, bias) MG_NORM_N(3, s, bias)
#ifdef WRITE_FP8
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(n0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(n1);
            const bfloat128 b2 = v_convert_f32_to_bf16_all_b(n2);
            const bfloat128 b3 = v_convert_f32_to_bf16_all_b(n3);
            v_bf16_st_tnsr(c0, y, b0); v_bf16_st_tnsr(c1, y, b1);
            v_bf16_st_tnsr(c2, y, b2); v_bf16_st_tnsr(c3, y, b3);
            bfloat256 q0, q1;
            q0.v1 = v_bf16_mul_b(b0, cs_v); q0.v2 = v_bf16_mul_b(b1, cs_v);
            q1.v1 = v_bf16_mul_b(b2, cs_v); q1.v2 = v_bf16_mul_b(b3, cs_v);
            v_f8_st_tnsr(c0, y_fp8, convert_bfloat256_to_minifloat256(q0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            v_f8_st_tnsr(c2, y_fp8, convert_bfloat256_to_minifloat256(q1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#else
            NORM_ST(0) NORM_ST(1) NORM_ST(2) NORM_ST(3)
#endif
        }
#ifdef WRITE_FP8
        for (; k + 256 <= C; k += 256) {
            MG_NORM_LD(0, x, w) MG_NORM_LD(1, x, w)
            MG_NORM_N(0, s, bias) MG_NORM_N(1, s, bias)
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(n0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(n1);
            v_bf16_st_tnsr(c0, y, b0); v_bf16_st_tnsr(c1, y, b1);
            bfloat256 q0;
            q0.v1 = v_bf16_mul_b(b0, cs_v); q0.v2 = v_bf16_mul_b(b1, cs_v);
            v_f8_st_tnsr(c0, y_fp8, convert_bfloat256_to_minifloat256(q0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
#else
        for (; k < C; k += 128) {
            MG_NORM_LD(0, x, w)
            MG_NORM_N(0, s, bias)
            NORM_ST(0)
        }
#endif
    }
}
