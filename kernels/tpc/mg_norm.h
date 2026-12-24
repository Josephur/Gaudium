// Row RMS scale and the normalising pass of the Muse Glimmer norm kernels (mg_rmsnorm, mg_post_norm_add, mg_rmsnorm_fp8, mg_resnorm).
//   s = rsqrt(mean(f32(x)^2) + eps),  n = f32(x) * s * (bias + f32(w))
// The squares of the even and of the odd lanes are added up in channel order, each in its own accumulator, then the
// two accumulators and their 64 lanes are folded. The normalising pass takes four vectors at a time, their loads
// first, and works both F32 halves of a vector with one dual instruction (add x2, mul x2).
// TODO(rusty-bends-overhaul): the order of the additions and of the two products is part of the model's rounding
// (bit-identical to the one-vector-at-a-time kernels this header replaced: simulator A/B over random rows).
#ifndef MG_NORM_H
#define MG_NORM_H
#define MG_NORM_WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MG_NORM_MOVDG(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, MG_NORM_WRA, (inc))
#define MG_NORM_REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MG_NORM_MOVDG(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MG_NORM_MOVDG(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
// 1 / sqrt(x) of a normal x > 0 without the function tables, so that a kernel keeps the large vector memory: a first value from the
// halved exponent (3.4 % off), then three Newton steps y + y (1/2 - x/2 y y) (0.2 %, 5e-6, 3e-11).
static inline float64 mg_rsqrt(const float64 x)
{
    const float64 hf = 0.5f, h = v_f32_mul_b(x, 0.5f);
    const int64 i = 0x5f375a86 - ((*(const int64*)&x) >> 1);
    float64 y = *(const float64*)&i;
    y = v_f32_mac_b(y, v_f32_mac_b(v_f32_mul_b(h, y), y, hf, SW_NEG, 1, 0), y, 0, 1, 0);
    y = v_f32_mac_b(y, v_f32_mac_b(v_f32_mul_b(h, y), y, hf, SW_NEG, 1, 0), y, 0, 1, 0);
    y = v_f32_mac_b(y, v_f32_mac_b(v_f32_mul_b(h, y), y, hf, SW_NEG, 1, 0), y, 0, 1, 0);
    return y;
}
static inline uchar256 mg_norm_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
// The lane patterns of the fold: declare once a kernel.
#define MG_NORM_PATTERNS \
    const uchar256 mg_l16 = (read_lane_id_1b_b() >> 2) & 15; \
    const uchar256 mg_p8 = mg_norm_pat(mg_l16, 8), mg_p4 = mg_norm_pat(mg_l16, 4), mg_p2 = mg_norm_pat(mg_l16, 2), mg_p1 = mg_norm_pat(mg_l16, 1);
#define MG_NORM_SQ(f_) { const float128 _q = v_f32_mul_x2_b(f_, f_.v1, f_.v2); mg_acc = v_f32_add_x2_b(mg_acc, _q.v1, _q.v2); }
// s_ = the scale of row p_ of x_ {C_, T}.
#define MG_NORM_SCALE(s_, x_, p_, C_, eps_, invc_) float64 s_; { \
    float128 mg_acc; mg_acc.v1 = 0.f; mg_acc.v2 = 0.f; \
    int5 _c = {0, p_, 0, 0, 0}; \
    int _k = 0; \
    for (; _k + 512 <= C_; _k += 512) { \
        _c[0] = _k;       const bfloat128 _x0 = v_bf16_ld_tnsr_b(_c, x_); \
        _c[0] = _k + 128; const bfloat128 _x1 = v_bf16_ld_tnsr_b(_c, x_); \
        _c[0] = _k + 256; const bfloat128 _x2 = v_bf16_ld_tnsr_b(_c, x_); \
        _c[0] = _k + 384; const bfloat128 _x3 = v_bf16_ld_tnsr_b(_c, x_); \
        const float128 _f0 = v_convert_bf16_to_f32_all_b(_x0), _f1 = v_convert_bf16_to_f32_all_b(_x1); \
        const float128 _f2 = v_convert_bf16_to_f32_all_b(_x2), _f3 = v_convert_bf16_to_f32_all_b(_x3); \
        MG_NORM_SQ(_f0) MG_NORM_SQ(_f1) MG_NORM_SQ(_f2) MG_NORM_SQ(_f3) \
    } \
    for (; _k < C_; _k += 128) { \
        _c[0] = _k; \
        const float128 _f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_c, x_)); \
        MG_NORM_SQ(_f) \
    } \
    s_ = mg_rsqrt(MG_NORM_REDUCE64(mg_acc.v1 + mg_acc.v2, mg_p8, mg_p4, mg_p2, mg_p1) * invc_ + eps_); }
// Vector i_ of a group at channel k of row p: its loads, then n = f32(x) * s * (bias + f32(w)).
#define MG_NORM_LD(i_, x_, w_) const int5 c##i_ = {k + 128 * i_, p, 0, 0, 0}; const int5 d##i_ = {k + 128 * i_, 0, 0, 0, 0}; \
    const bfloat128 xb##i_ = v_bf16_ld_tnsr_b(c##i_, x_); const bfloat128 wb##i_ = v_bf16_ld_tnsr_b(d##i_, w_);
#define MG_NORM_N(i_, s_, bias_) const float128 xf##i_ = v_convert_bf16_to_f32_all_b(xb##i_); \
    const float128 wf##i_ = v_convert_bf16_to_f32_all_b(wb##i_); \
    const float128 g##i_ = v_f32_add_x2_b(wf##i_, bias_, bias_); \
    const float128 xs##i_ = v_f32_mul_x2_b(xf##i_, s_, s_); \
    const float128 n##i_ = v_f32_mul_x2_b(xs##i_, g##i_.v1, g##i_.v2);
#endif
