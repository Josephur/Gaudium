// gaudium_ik_norm: the weighted RMS norm of an Inkling 2 layer on an f32 row:
//   y = bf16( x rsqrt(mean(x^2) + eps) w )
// in f32 with one rounding. One index-space member is one row and its sum of squares is accumulated in one fixed order, so a row has
// the same values in a pass of one row, of several rows and in a prefill tile.
//  in0 x f32 {H, T, NQ} split layout (slice j)   in1 w bf16 {H}   out0 y bf16 {H, T}.   index space {T}.   scalars: j, eps (f32 bits)
#include "ik_common.h"
void main(tensor x, tensor w, tensor y, int j, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(y, 0), NB = H / 128;
    const float eps = *(float*)&eps_bits, invh = 1.0f / (float)H;
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        int5 c = {0, t, j, 0, 0};
#define TERM(b_, a_) { const float128 v = NEXTF(x, c); a_ = MAC2(v, v.v1, v.v2, a_); }
        SUM_BLOCKS(a0, a1, TERM)
        const float64 r = ik_rsqrt(MAC1(REDUCE64(SUM4(a0, a1), P8, P4, P2, P1), invh, (float64)eps));
        int5 cw = {0, 0, 0, 0, 0}, co = {0, t, 0, 0, 0};
        c[0] = 0;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 g = NEXTB(w, cw), v = NEXTF(x, c);
            PUTNB(y, co, MUL2(MUL2(v, r, r), g.v1, g.v2))
        }
    }
}
