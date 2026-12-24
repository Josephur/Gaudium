// gaudium_resnorm: the end of a half layer with a norm on its output, and the norm the next half starts with, in one pass over rows.
//   sum = bf16( res + bf16( x s(x, eps1) g1 ) )                    -DSCALE: bf16( sum ls ), the layer's output scale
//   y   = fp8( bf16( sum s(sum, eps2) g2 cs ) ), rounded half to even, clipped to +-240             -DBF16: bf16( sum s(sum, eps2) g2 )
// with s(x, eps) = 1 / sqrt(mean(x^2) + eps) and the gains g = w, or g = 1 + w with -DCENTERED (weights stored less one). Every step
// and every rounding is that of the kernels it stands for: mg_post_norm_add with mg_rmsnorm or mg_rmsnorm_fp8 (-DCENTERED), and
// ga_resnorm, whose builds have the same operands. Only the square root differs: it works without the function tables (mg_norm.h).
//  in0 x bf16 {C, T}, in1 w1 bf16 {N}, in2 res bf16 {C, T}, [in3 ls bf16 {128 or more}, equal lanes,] in w2 bf16 {N}, [in sc f32 {64},]
//  out0 sum bf16 {C, T}, out1 y {C, T}.   index space {T}.   scalars: eps1, eps2 (f32 bits), [cidx: cs = sc[cidx], a power of two]
//  N <= C <= 6656, both multiples of 256; channels N .. C of x and res hold zeros and stay zero.
// Three rows are under way at once: the squares of row r, the sum of row r - 1 and the norm of row r - 2. The gains are read once a
// box and stay in the vector memory. That is why the kernel must not use the function tables: they would take 64 KiB of the 80.
#include "mg_norm.h"
#define TV 52
__local__ float64 G1[2 * TV], G2[2 * TV];   // g1, g2 cs
__local__ bfloat128 XR[TV], YR[TV];         // the last row read, the last sum
#define EACH2(m_) m_(0) m_(1)
#define EACH4(m_) m_(0) m_(1) m_(2) m_(3)
#define AT(i_, r_) ((int5){(k + i_) * 128, r_, 0, 0, 0})
#define LDL(i_) const bfloat128 x##i_ = XR[k + i_], v##i_ = YR[k + i_]; float128 g##i_, h##i_; \
    if (b_) { g##i_.v1 = G1[2 * (k + i_)]; g##i_.v2 = G1[2 * (k + i_) + 1]; } if (c_) { h##i_.v1 = G2[2 * (k + i_)]; h##i_.v2 = G2[2 * (k + i_) + 1]; }
#define LDT(i_) bfloat128 n##i_, e##i_; if (a_) n##i_ = v_bf16_ld_tnsr_b(AT(i_, r), x); if (b_) e##i_ = v_bf16_ld_tnsr_b(AT(i_, r - 1), res);
#ifdef SCALE
#define SCALED(y_) v_bf16_mul_b(y_, lsv)
#else
#define SCALED(y_) (y_)
#endif
#define ACT(i_) if (a_) { aa = v_bf16_mac_acc32_b(n##i_, n##i_, aa); XR[k + i_] = n##i_; } \
    if (b_) { const float128 _f = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(x##i_), s, s); \
        const bfloat128 _y = SCALED(v_bf16_add_b(e##i_, v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(_f, g##i_.v1, g##i_.v2)))); \
        ab = v_bf16_mac_acc32_b(_y, _y, ab); YR[k + i_] = _y; v_bf16_st_tnsr(AT(i_, r - 1), sum, _y); }
#define NRM(i_) v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v##i_), t, t), h##i_.v1, h##i_.v2))
#ifdef BF16
#define OUT2(i_, j_) if (c_) { v_bf16_st_tnsr(AT(i_, r - 2), y, NRM(i_)); v_bf16_st_tnsr(AT(j_, r - 2), y, NRM(j_)); }
#else
#define OUT2(i_, j_) if (c_) { bfloat256 _q; _q.v1 = NRM(i_); _q.v2 = NRM(j_); \
        v_f8_st_tnsr(AT(i_, r - 2), y, convert_bfloat256_to_minifloat256(_q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }
#endif
#define ROT1(a_) MG_NORM_MOVDG(a_, 1, 2, 3, 0, a_)
// One pass over the channels, then the scales of row r (lane groups 0, 1) and of the sum of row r - 1 (groups 2, 3) in one vector.
#define PASS(A_, B_, C_) { const bool a_ = A_, b_ = B_, c_ = C_; \
    float128 aa, ab; aa.v1 = 0.f; aa.v2 = 0.f; ab.v1 = 0.f; ab.v2 = 0.f; \
    _Pragma("nounroll") for (int k = 0; k + 4 <= nv; k += 4) { EACH4(LDL) EACH4(LDT) EACH4(ACT) OUT2(0, 1) OUT2(2, 3) } \
    if (nv & 2) { const int k = nv - 2; EACH2(LDL) EACH2(LDT) EACH2(ACT) OUT2(0, 1) } \
    if (a_ || b_) { \
        float64 p = aa.v1 + aa.v2, q = ab.v1 + ab.v2; \
        p = p + ROT1(p); q = q + ROT1(q); \
        float64 u = v_f32_mov_dual_group_all_b(q, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), p) \
                  + v_f32_mov_dual_group_all_b(p, 0xFFFFFFFF, 2, 3, 0, 0, MkWrA(0b11, 0b11, 0, 0), q); \
        u = u + v_f32_shuffle_b(u, mg_p8, 0, u); u = u + v_f32_shuffle_b(u, mg_p4, 0, u); \
        u = u + v_f32_shuffle_b(u, mg_p2, 0, u); u = u + v_f32_shuffle_b(u, mg_p1, 0, u); \
        u = mg_rsqrt(v_f32_add_b(v_f32_mul_b(u, invc), eps)); \
        s = MG_NORM_MOVDG(u, 0, 1, 0, 1, u); t = MG_NORM_MOVDG(u, 2, 3, 2, 3, u); \
    } }

#ifdef SCALE
#define LS_ tensor ls,
#else
#define LS_
#endif
#ifdef BF16
#define SC_
#define CIDX_
#else
#define SC_ tensor sc,
#define CIDX_ , int cidx
#endif
void main(tensor x, tensor w1, tensor res, LS_ tensor w2, SC_ tensor sum, tensor y, int eps1_bits, int eps2_bits CIDX_)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    MG_NORM_PATTERNS
    const int nv = get_dim_size(x, 0) >> 7, nw = get_dim_size(w1, 0) >> 7;
    const float invc = 1.0f / (float)get_dim_size(w1, 0);
    const float64 eps1 = *(float*)&eps1_bits, eps2 = *(float*)&eps2_bits;
    const float64 eps = v_f32_mov_dual_group_all_b(eps2, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), eps1);
#ifdef BF16
    const float cs = 1.0f;
#else
    const float cs = s_f32_ld_g(gen_addr(((int5){cidx, 0, 0, 0, 0}), sc));
#endif
#ifdef CENTERED
    const float bias = 1.0f;
#else
    const float bias = 0.0f;
#endif
#ifdef SCALE
    const bfloat128 lsv = v_bf16_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), ls);
#endif
#pragma nounroll
    for (int k = 0; k < nv; k += 2) {
#define GAIN(i_) { const float64 on = k < nw ? 1.0f : 0.0f, b = bias * on, c = cs * on; \
        const float128 _g = v_f32_add_x2_b(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(AT(i_, 0), w1)), on, on), b, b); \
        const float128 _h = v_f32_mul_x2_b(v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(AT(i_, 0), w2)), b, b), c, c); \
        G1[2 * (k + i_)] = _g.v1; G1[2 * (k + i_) + 1] = _g.v2; G2[2 * (k + i_)] = _h.v1; G2[2 * (k + i_) + 1] = _h.v2; }
        EACH2(GAIN)
    }
    float64 s = 0.f, t = 0.f;
    const int r0 = idx[0], r1 = idx[0] + isz[0];
    int r = r0;
    PASS(1, 0, 0)
    ++r;
    if (r < r1) {
        PASS(1, 1, 0)
        ++r;
#pragma nounroll
        for (; r < r1; ++r) PASS(1, 1, 1)
        PASS(0, 1, 1)
    } else PASS(0, 1, 0)
    ++r;
    PASS(0, 0, 1)
}
