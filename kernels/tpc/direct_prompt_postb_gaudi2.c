// Complete two adjacent heads per FP8 store. The ratio tensor is FP32.
#include "gdn_shape.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
static inline bfloat128 gated(tensor o, tensor z, tensor r,
                             float64 wa, float64 wb, bfloat128 scale,
                             int h, int t)
{
    int5 oc = {0, t & 63, h, t >> 6, 0};
    float64 a = v_f32_ld_tnsr_b(oc, o);
    oc[0] = 64;
    float64 b = v_f32_ld_tnsr_b(oc, o);
    int5 rc = {0, t, h, 0, 0};
    float64 inv = v_f32_ld_tnsr_b(rc, r);
    int5 zc = {GDN_QKV + 128 * h, t, 0, 0, 0};
    float128 gate = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, z));
    float128 value;
    value.v1 = (a * inv) * wa * (gate.v1 * v_sigmoid_f32(gate.v1));
    value.v2 = (b * inv) * wb * (gate.v2 * v_sigmoid_f32(gate.v2));
    return v_bf16_mul_b(v_convert_f32_to_bf16_all_b(value), scale);
}
void main(tensor o, tensor qkvz, tensor norm_w, tensor cs, tensor r, tensor core, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int5 wc = {0, 0, 0, 0, 0};
    float64 wa = v_f32_ld_tnsr_b(wc, norm_w); wc[0] = 64; float64 wb = v_f32_ld_tnsr_b(wc, norm_w);

    // Load scalar cast multiplier through the L2-cached tensor load path (avoids multi-TPC scalar ld_g contention).
    float64 cs0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs);
    cs0 = v_f32_shuffle_b(cs0, (uchar256)0x80, 0, cs0);
    cs0 = MOVDG_ALL(cs0, 0, 0, 0, 0, cs0);
    float128 cs_pair; cs_pair.v1 = cs0; cs_pair.v2 = cs0;
    const bfloat128 cs_v = v_convert_f32_to_bf16_all_b(cs_pair);

    for (int hp = idx[0]; hp < idx[0]+isz[0]; ++hp) {
#pragma unroll 2
        for (int t = 0; t < T; ++t) {
            bfloat256 qp;
            qp.v1 = gated(o,qkvz,r,wa,wb,cs_v,2*hp,t);
            qp.v2 = gated(o,qkvz,r,wa,wb,cs_v,2*hp+1,t);
            int5 cc = {256*hp,t,0,0,0};
            v_f8_st_tnsr(cc, core, convert_bfloat256_to_minifloat256(qp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
