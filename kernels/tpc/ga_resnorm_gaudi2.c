// gaudium_ga_resnorm: the end of a Gemma 4 sublayer and the norm the next one starts with, in one pass over a row:
//   n   = bf16( x (mean x^2 + eps)^-1/2 w1 )      the sublayer's output norm
//   sum = bf16( res + n )                         the residual
//   sum = bf16( sum ls )                          -DSCALE only: the layer's output scale
//   y   = bf16( sum (mean sum^2 + eps)^-1/2 w2 )  the next sublayer's input norm, of the ROUNDED sum
// Every step and every rounding is that of the chain it stands for (ga_rmsnorm_pad, direct_df_add, direct_chscale, ga_rmsnorm_pad),
// with the additions of both sums of squares in the same order, so a row has the same bits either way.
//  in0 x bf16 {C, P}   in1 w1 bf16 {N}   in2 res bf16 {C, P}   [in3 ls bf16 {128 or more}, equal lanes]   in w2 bf16 {N}
//  out0 sum bf16 {C, P}   out1 y bf16 {C, P}.   index space {P}.   scalar: eps (f32 bits)
//  N <= C, both multiples of 128; channels N..C of both outputs are written zero (see ga_rmsnorm_pad).
//  The second norm takes the sums from VLM: a tensor load after the store of the same address may read the old bytes.
//  -DFP8: y is fp8 {C, P}, the row above times the power of two sc[cidx] (sc f32 {64}, the layer's factors, read behind w2), rounded
//  half to even and clipped; C and N are multiples of 256.   scalars: eps, cidx
//  -DCLIP: x is held inside pair `at` of the table bounds f32 {64} (clip_bounds.h), read behind w2, and y inside pair at + 1.
//  scalar: at, the last
//  -DBARE: x joins the residual as it is: no first norm, and no w1
#include "clip_bounds.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }

#define LD(i_, t_) const bfloat128 t_##_##i_ = v_bf16_ld_tnsr_b(((int5){k + 128 * i_, p, 0, 0, 0}), t_);
#define LDX(i_) const bfloat128 x_##i_ = CLIP_TO_BF16(x, v_bf16_ld_tnsr_b(((int5){k + 128 * i_, p, 0, 0, 0}), x));
#define LDW(i_, t_) const bfloat128 t_##_##i_ = v_bf16_ld_tnsr_b(((int5){k + 128 * i_, 0, 0, 0, 0}), t_);
#ifdef BARE
#define WIDTH w2
#define LDW1(i_)
#else
#define WIDTH w1
#define LDW1(i_) LDW(i_, w1)
#endif
#define SQ(v_) { const float128 _f = v_convert_bf16_to_f32_all_b(v_); a1 = a1 + _f.v1 * _f.v1; a2 = a2 + _f.v2 * _f.v2; }
// bf16(f32(v) s f32(w))
#define NORMED(v_, s_, w_) ({ const float128 _f = v_convert_bf16_to_f32_all_b(v_), _g = v_convert_bf16_to_f32_all_b(w_); \
    float128 _o; _o.v1 = _f.v1 * s_ * _g.v1; _o.v2 = _f.v2 * s_ * _g.v2; v_convert_f32_to_bf16_all_b(_o); })
#ifdef SCALE
#define SUM(i_) const bfloat128 r##i_ = v_bf16_mul_b(res_##i_ + NORMED(x_##i_, s1, w1_##i_), lsv);
#elif defined(BARE)
#define SUM(i_) const bfloat128 r##i_ = res_##i_ + x_##i_;
#else
#define SUM(i_) const bfloat128 r##i_ = res_##i_ + NORMED(x_##i_, s1, w1_##i_);
#endif
#define KEEP(i_) SV[(k >> 7) + i_] = r##i_; v_bf16_st_tnsr(((int5){k + 128 * i_, p, 0, 0, 0}), sum, r##i_);
#define TO_FP8(p_, q_) ({ bfloat256 _b; _b.v1 = (p_); _b.v2 = (q_); convert_bfloat256_to_minifloat256(_b, SW_LINEAR | SW_RHNE | SW_CLIP_FP); })
#define OUT8(i_, j_) v_f8_st_tnsr(((int5){k + 128 * i_, p, 0, 0, 0}), y, TO_FP8(NORMED(SV[(k >> 7) + i_], s2, w2_##i_), NORMED(SV[(k >> 7) + j_], s2, w2_##j_)));
#define OUT(i_) v_bf16_st_tnsr(((int5){k + 128 * i_, p, 0, 0, 0}), y, CLIP_TO_BF16(y, NORMED(SV[(k >> 7) + i_], s2, w2_##i_)));

__local__ bfloat128 SV[48];   // one row's sums: N <= 6144

#if defined(SCALE) && defined(FP8)
void main(tensor x, tensor w1, tensor res, tensor ls, tensor w2, tensor sc, tensor sum, tensor y, int eps_bits, int cidx)
#elif defined(SCALE)
void main(tensor x, tensor w1, tensor res, tensor ls, tensor w2, tensor sum, tensor y, int eps_bits)
#elif defined(FP8)
void main(tensor x, tensor w1, tensor res, tensor w2, tensor sc, tensor sum, tensor y, int eps_bits, int cidx)
#elif defined(BARE)
void main(tensor x, tensor res, tensor w2, tensor bounds, tensor sum, tensor y, int eps_bits, int at)
#elif defined(CLIP)
void main(tensor x, tensor w1, tensor res, tensor w2, tensor bounds, tensor sum, tensor y, int eps_bits, int at)
#else
void main(tensor x, tensor w1, tensor res, tensor w2, tensor sum, tensor y, int eps_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int C = get_dim_size(x, 0), N = get_dim_size(WIDTH, 0);
    const float eps = *(float*)&eps_bits, invc = 1.0f / (float)N;
    const bfloat128 zero = 0;
    CLIP_BOUNDS_BF16(x, at)
    CLIP_BOUNDS_BF16(y, at + 1)
#ifdef FP8
    const minifloat256 zero8 = 0;
    const int5 fc = {cidx, 0, 0, 0, 0};
    const float cs = s_f32_ld_g(gen_addr(fc, sc));
#endif
#ifdef SCALE
    const bfloat128 lsv = v_bf16_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), ls);
#endif
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        float64 a1 = 0.f, a2 = 0.f; int k = 0;
#ifndef BARE
        for (; k + 512 <= N; k += 512) { LDX(0) LDX(1) LDX(2) LDX(3) SQ(x_0) SQ(x_1) SQ(x_2) SQ(x_3) }
        for (; k < N; k += 128) { LDX(0) SQ(x_0) }
        const float64 s1 = v_rsqrt_f32(REDUCE64(a1 + a2, P8, P4, P2, P1) * invc + eps);
#endif
        a1 = 0.f; a2 = 0.f;
        for (k = 0; k + 512 <= N; k += 512) {
            LDX(0) LDX(1) LDX(2) LDX(3) LD(0, res) LD(1, res) LD(2, res) LD(3, res) LDW1(0) LDW1(1) LDW1(2) LDW1(3)
            SUM(0) SUM(1) SUM(2) SUM(3) KEEP(0) KEEP(1) KEEP(2) KEEP(3) SQ(r0) SQ(r1) SQ(r2) SQ(r3) }
        for (; k < N; k += 128) { LDX(0) LD(0, res) LDW1(0) SUM(0) KEEP(0) SQ(r0) }
#ifdef FP8
        const float64 s2 = v_rsqrt_f32(REDUCE64(a1 + a2, P8, P4, P2, P1) * invc + eps) * cs;
        for (k = 0; k + 512 <= N; k += 512) { LDW(0, w2) LDW(1, w2) LDW(2, w2) LDW(3, w2) OUT8(0, 1) OUT8(2, 3) }
        for (; k < N; k += 256) { LDW(0, w2) LDW(1, w2) OUT8(0, 1) }
        for (; k < C; k += 256) { int5 c = {k, p, 0, 0, 0}; v_f8_st_tnsr(c, y, zero8);
            v_bf16_st_tnsr(c, sum, zero); c[0] = k + 128; v_bf16_st_tnsr(c, sum, zero); }
#else
        const float64 s2 = v_rsqrt_f32(REDUCE64(a1 + a2, P8, P4, P2, P1) * invc + eps);
        for (k = 0; k + 512 <= N; k += 512) { LDW(0, w2) LDW(1, w2) LDW(2, w2) LDW(3, w2) OUT(0) OUT(1) OUT(2) OUT(3) }
        for (; k < N; k += 128) { LDW(0, w2) OUT(0) }
        for (; k < C; k += 128) { const int5 c = {k, p, 0, 0, 0}; v_bf16_st_tnsr(c, sum, zero); v_bf16_st_tnsr(c, y, zero); }
#endif
    }
}
