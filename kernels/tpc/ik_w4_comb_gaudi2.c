// gaudium_ik_w4_comb: weighted sum of the K routed expert outputs into BF16 {H, T} in ascending k (= expert id) order.
//   in0 y   f32  {H, K, T}   deinterleaved per 128 channels (gaudium_ik_w4_dn / _w8_dn)
//   in1 w   f32  {K, T}      router weights (gaudium_ik_route_r)
//   out0 out bf16 {H, T}
//   index space {H / 128, T}.   scalar: K (<= 12)
#include "moe_w4_common.h"
#include "ik_comb.h"

void main(tensor y, tensor w, tensor out, int K)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    for (int t = off[1]; t < off[1] + sz[1]; ++t) {
        int5 wc = {0, t, 0, 0, 0};
        const float64 wr = MOVDG_F(v_f32_ld_tnsr_b(wc, w), 0, 0, 0, 0);
        for (int c = off[0]; c < off[0] + sz[0]; ++c) {
            IK_COMB_ROW(r, y, wr, c, t, K)
            int5 oc = {128 * c, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(r, SW_RHNE));
        }
    }
}
