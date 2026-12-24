// gaudium_mg_swiglu: the activation of the Muse Glimmer MLP (and of its drafter's), silu(gate) * up.
//   out = bf16( bf16(silu(g)) up )                                 -DBF16 (mg_swiglu_bf16)
//   out = fp8( bf16( bf16(silu(g)) up ) cs ),  g = gs gate         (mg_swiglu_fp8), rounded half to even, clipped to +-240
// The FP8 projections before it leave static powers of two: gs undoes the one on the gate, cs joins the one on up with the scale of
// the output. Both go into one BF16 factor, as exact as two. The function is that of sigmoid_lut.h.
// in0 gate bf16 {I, T}, in1 up bf16 {I, T}, [in2 sc f32 {64},] out0 out {O, T}.  I a multiple of 256 (19968 = 78 * 256).
// index space {I / 256, T}. scalars: [gidx, cidx: the slots of gs and cs in sc,] first: the channel of out that takes channel 0
// (a block of the MLP's columns ends in the row of all of them, I + first <= O).
// The blocks of 256 channels of a box are one list, row after row, taken two (four vectors) an iteration: the lookups of the next
// two run beside the products of these two.
#include "sigmoid_lut.h"
#ifdef BF16
#define SWI_ST(c_, i_, j_) { int5 _c = c_; _c[0] += first; v_bf16_st_tnsr(_c, out, o##i_); _c[0] += 128; v_bf16_st_tnsr(_c, out, o##j_); }
void main(tensor gate, tensor up, tensor out, int first)
#else
#define SWI_ST(c_, i_, j_) { bfloat256 q; q.v1 = o##i_; q.v2 = o##j_; int5 _c = c_; _c[0] += first; \
    v_f8_st_tnsr(_c, out, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }
void main(tensor gate, tensor up, tensor sc, tensor out, int gidx, int cidx, int first)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef BF16
    const float gs = 1.0f, cs = 1.0f;
#else
    const int5 gc_ = {gidx, 0, 0, 0, 0};
    const int5 cc_ = {cidx, 0, 0, 0, 0};
    const float gs = s_f32_ld_g(gen_addr(gc_, sc)), cs = s_f32_ld_g(gen_addr(cc_, sc));
#endif
    const float64 hf = gs * 0.5f, kf = gs * 0.5f * cs;
    const bfloat128 h_v = v_convert_f32_to_bf16_all_b(sig_pair(hf, hf)), k_v = v_convert_f32_to_bf16_all_b(sig_pair(kf, kf));
    const int b0 = idx[0] * 256, b1 = b0 + isz[0] * 256;
    const int n = isz[0] * isz[1];
    int5 ca = {b0, idx[1], 0, 0, 0}, cb = ca;
// to the next block, where there is one
#define STEP(c_, more_) { const int _w = c_[0] + 256 >= b1, _m = (more_); c_[0] += _m * (256 - _w * (b1 - b0)); c_[1] += _m * _w; }
    STEP(cb, n > 1)
    bfloat128 g0, g1, g2, g3, u0, u1, u2, u3, m0, m1, m2, m3;
    float128 r0, r1, r2, r3;
#define LOAD2(c_, G0, U0, G1, U1) { int5 _c = c_; G0 = v_bf16_ld_tnsr_b(_c, gate); U0 = v_bf16_ld_tnsr_b(_c, up); _c[0] += 128; \
    G1 = v_bf16_ld_tnsr_b(_c, gate); U1 = v_bf16_ld_tnsr_b(_c, up); }
#define OUT(i_) const bfloat128 o##i_ = v_bf16_mul_b(v_bf16_mul_b(SIG_SILU(i_, g##i_), u##i_), k_v);
#define STAGE_B OUT(0) OUT(1) OUT(2) OUT(3)
    LOAD2(ca, g0, u0, g1, u1) LOAD2(cb, g2, u2, g3, u3)
    SIG_A(0, g0, h_v) SIG_A(1, g1, h_v) SIG_A(2, g2, h_v) SIG_A(3, g3, h_v)
#pragma nounroll
    for (int j = 2; j < n; j += 2) {
        int5 na = cb; STEP(na, 1) int5 nb = na; STEP(nb, j + 1 < n)
        bfloat128 h0, h1, h2, h3, v0, v1, v2, v3;
        LOAD2(na, h0, v0, h1, v1) LOAD2(nb, h2, v2, h3, v3)
        STAGE_B
        SIG_A(0, h0, h_v) SIG_A(1, h1, h_v) SIG_A(2, h2, h_v) SIG_A(3, h3, h_v)
        SWI_ST(ca, 0, 1) SWI_ST(cb, 2, 3)
        g0 = h0; g1 = h1; g2 = h2; g3 = h3; u0 = v0; u1 = v1; u2 = v2; u3 = v3; ca = na; cb = nb;
    }
    {
        STAGE_B
        SWI_ST(ca, 0, 1) SWI_ST(cb, 2, 3)
    }
}
