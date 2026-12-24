// gaudium_ik_gin: the input of an Inkling 2 message gate: the layer's state h and the message m of the previous pass over the
// looped layers, each normalised without a weight, side by side:
//   out = bf16( [ h rsqrt(mean(h^2) + eps) | m rsqrt(mean(m^2) + eps) ] )
//  in0 h f32 {H, T, NQH} split layout (slice jh)   in1 m f32 {H, T, NQM} split layout (slice jm)
//  out0 out bf16 {2 H, T}: channels [0, H) from h, [H, 2 H) from m, the checkpoint's order
//  index space {T}.   scalars: jh, jm, eps (f32 bits)
#include "ik_common.h"
void main(tensor h, tensor m, tensor out, int jh, int jm, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(h, 0), NB = H / 128;
    const float eps = *(float*)&eps_bits, invh = 1.0f / (float)H;
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        int5 ch = {0, t, jh, 0, 0}, cm = {0, t, jm, 0, 0};
#define TERM_H(b_, a_) { const float128 v = NEXTF(h, ch); a_ = MAC2(v, v.v1, v.v2, a_); }
#define TERM_M(b_, a_) { const float128 v = NEXTF(m, cm); a_ = MAC2(v, v.v1, v.v2, a_); }
        SUM_BLOCKS(h0, h1, TERM_H)
        SUM_BLOCKS(m0, m1, TERM_M)
        float128 n;
        n.v1 = SUM4(h0, h1); n.v2 = SUM4(m0, m1);
        n.v1 = REDUCE64(n.v1, P8, P4, P2, P1); n.v2 = REDUCE64(n.v2, P8, P4, P2, P1);
        const float64 rh = ik_rsqrt(MAC1(n.v1, invh, (float64)eps)), rm = ik_rsqrt(MAC1(n.v2, invh, (float64)eps));
        int5 oh = {0, t, 0, 0, 0}, om = {H, t, 0, 0, 0};
        ch[0] = 0; cm[0] = 0;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 x = NEXTF(h, ch), y = NEXTF(m, cm);
            PUTNB(out, oh, MUL2(x, rh, rh)) PUTNB(out, om, MUL2(y, rm, rm))
        }
    }
}
