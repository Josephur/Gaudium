// gaudium_ik_dqprep: the block drafter's query, key and value heads of the T block rows (row t at position cursor + t):
//   q, k = rope( bf16( x rsqrt(mean(x^2) + eps) w ), pos )      v = the projection (split channel order, as in gaudium_ik_dkv)
// The block attends its own keys without a causal mask, beside the layer's context state.
//  in0 q bf16 {128 NH, T}   in1 kv bf16 {256 NKV, T} (key heads, then value heads)   in2 qn_w bf16 {128}   in3 kn_w bf16 {128}
//  in4 rope_hi   in5 rope_lo (ik_mtp.h)   in6 cursor i32 {1}
//  out0 qb  bf16 {128, GQ T, NKV nch}: row hl T + t of batch ch NKV + g = query head GQ g + hl of row t, the same rows in every chunk
//  out1 qbb bf16 {128, GQ T, NKV}: the same rows once (for the block keys)
//  out2 kb  bf16 {128, 128, NKV}: key of row t at row t, zero beyond T
//  out3 vb  bf16 {128, 128, NKV}: value of row t at row VPERM(t), zero elsewhere
//  index space {NH + NKV}: the query heads, then the key / value heads.   scalars: T, GQ, eps (f32 bits)
#include "ik_common.h"
#include "ik_mtp.h"
#include "draft_rms4.h"

void main(tensor q, tensor kv, tensor qn_w, tensor kn_w, tensor rope_hi, tensor rope_lo, tensor cursor,
          tensor qb, tensor qbb, tensor kb, tensor vb, int T, int GQ, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int64 lane = (int64)read_lane_id_4b_b();
    const float eps = *(float*)&eps_bits;
    const int NKV = get_dim_size(kb, 2), NH = NKV * GQ, NCH = get_dim_size(qb, 2) / NKV;
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int query = i < NH;
        const int g = query ? i / GQ : i - NH;
        const int hl = i - g * GQ;
        const float128 weight = query ? IK_LDH(qn_w, 0, 0, 0) : IK_LDH(kn_w, 0, 0, 0);
        for (int start = 0; start < T; start += 4) {
            float128 rows[4];
            float64 scales;
#define LOAD_ROW(t_) (query ? IK_LDH(q, 128 * i, t_, 0) : IK_LDH(kv, 128 * g, t_, 0))
            DRAFT_RMS4(rows, scales, start, T, LOAD_ROW);
#undef LOAD_ROW
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = start + j;
                if (t >= T) continue;
                const float64 r = DRAFT_SCALE(scales, j);
                const float128 x = RBF(rows[j].v1 * r * weight.v1, rows[j].v2 * r * weight.v2);
                const float128 rot = IK_ROPE(x, rope_hi, rope_lo, cur + t, lane);
                const bfloat128 rb = v_convert_f32_to_bf16_all_b(rot);
                if (query) {
                    int5 oc = {0, hl * T + t, g, 0, 0};
                    v_bf16_st_tnsr(oc, qbb, rb);
                    for (int ch = 0; ch < NCH; ++ch) {
                        oc[2] = ch * NKV + g;
                        v_bf16_st_tnsr(oc, qb, rb);
                    }
                } else {
                    int5 oc = {0, t, g, 0, 0};
                    v_bf16_st_tnsr(oc, kb, rb);
                    oc[1] = VPERM(t);
                    const int5 vc = {128 * (NKV + g), t, 0, 0, 0};
                    v_bf16_st_tnsr(oc, vb, v_bf16_ld_tnsr_b(vc, kv));
                }
            }
        }
        if (!query) {
            // Complete the two 128-row blocks in their respective layouts.
            #pragma unroll 8
            for (int t = T; t < 128; ++t) {
                int5 oc = {0, t, g, 0, 0};
                v_bf16_st_tnsr(oc, kb, (bfloat128)0);
                oc[1] = VPERM(t);
                v_bf16_st_tnsr(oc, vb, (bfloat128)0);
            }
        }
    }
}
