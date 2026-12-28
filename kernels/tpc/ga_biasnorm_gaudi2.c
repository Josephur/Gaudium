// ga_biasnorm: the end of a dense product with a bias and the weightless norm behind it:
//   v = bf16( x + b ),   y = bf16( v (mean_c v^2 + eps)^-1/2 )
//  in0 x f32 {C, P}   in1 b f32 {C}, both in the order of their channels   out0 y bf16 {C, P}
//  C a multiple of 128, at most 3072.   index space {P}.   scalar: eps (f32 bits)
#include "vit_common.h"
#include "wh256.h"
__local__ float64 V[48];
void main(tensor x, tensor b, tensor y, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int C = get_dim_size(x, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)C;
    LANE_PATTERNS
    const uchar256 _l8 = _l16 & 7, GROUP = wh_shuf_enc((_l16 & 8) | ((_l8 & 3) << 1) | (_l8 >> 2));
    const int64 ln = (int64)read_lane_id_4b_b(), ODD = v_i32_and_b(v_i32_xor_b(v_i32_shr_b(ln, 2), v_i32_shr_b(ln, 3)), 1);
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        float64 a1 = 0.f, a2 = 0.f;
        #pragma unroll 4
        for (int k = 0; k < C; k += 128) {
            const float64 u = v_f32_ld_tnsr_b(((int5){k, p, 0, 0, 0}), x) + v_f32_ld_tnsr_b(((int5){k, 0, 0, 0, 0}), b);
            const float64 w = v_f32_ld_tnsr_b(((int5){k + 64, p, 0, 0, 0}), x) + v_f32_ld_tnsr_b(((int5){k + 64, 0, 0, 0, 0}), b);
            float128 o;
            WH_DEINTERLEAVE_PAIR(u, w, o.v1, o.v2, GROUP, P4, P8, ODD);
            o = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(o));
            V[k >> 6] = o.v1; V[(k >> 6) + 1] = o.v2;
            a1 = a1 + o.v1 * o.v1; a2 = a2 + o.v2 * o.v2;
        }
        const float64 s = v_rsqrt_f32(REDUCE_ADD(a1 + a2) * invc + eps);
        #pragma unroll 4
        for (int k = 0; k < C; k += 128) {
            float128 o; o.v1 = V[k >> 6] * s; o.v2 = V[(k >> 6) + 1] * s;
            v_bf16_st_tnsr(((int5){k, p, 0, 0, 0}), y, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
