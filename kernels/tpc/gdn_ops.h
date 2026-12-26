// gdn_ops.h: the element functions of the gated DeltaNet kernels around the recurrence, one definition for all of them.
#ifndef GDN_OPS_H
#define GDN_OPS_H

#ifndef WRA
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#endif
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))

// sum of all 64 lanes, result broadcast to every lane. PAT8/4/2/1: xor-butterfly shuffles inside each 16-lane dual group.
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s) {   // dest lane i <- source lane i ^ s within its dual group
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}
static inline float64 silu(float64 x) { return x * v_sigmoid_f32(x); }

// The decay of the gate. exp: EXPD, the Cody-Waite + degree-6 formula of the attention kernels, not the
// vendor v_exp_f32 (wrong by a factor ~2 at isolated inputs just below odd multiples of ln 2, on both signs).
// Every exp argument here is brought into EXPD's validated domains:
//   softplus(x) = max(x, 0) + log1p(exp(-|x|))        exp argument <= 0, log argument in (1, 2] (+ its exact rounding error)
//   exp(A_log)  per-head constant, A_log in [-5.6, 4.9] on Qwen3.8-27B: EXPD with the upper clamp at 88 (validated exhaustively on [-87, 88])
//   exp(g), g <= 0: EXPD; g < -87 gives 0 (the vendor exp and f32 underflow there too; EXPD alone would clamp at e^-87)
// -DVENDOR_EXP restores the old code (v_exp_f32 and softplus = log(1 + exp(x))) for A/B builds.
#define EXPD(d_) ({ float64 _d = v_f32_min_b(v_f32_max_b((d_), -87.0f), 88.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#ifdef VENDOR_EXP
static inline float64 softplus(float64 x) {
    float64 e = v_exp_f32(x);
    float64 sp = v_log_f32(e + 1.f);
    return v_f32_sel_grt_f32_b(x, 20.f, x, sp);     // x > 20 ? x : log(1 + exp(x))
}
#define EXPA(a) v_exp_f32(a)
#define EXPG(g) v_exp_f32(g)
#else
// log1p(e) for e = exp(-|x|) in (0, 1]: u = 1 + e rounds; c = e - (u - 1) is that rounding error EXACTLY (u in [1, 2], Sterbenz), and
// log1p(e) = log(u) + c/u + O(c^2) ~ log(u) + c (|c (1 - 1/u)| <= |c| e: below 1 ulp of log1p(e)). Without c, log(1 + e) is 0 for
// e < 2^-25 (x < -17.3) and loses relative precision below e ~ 2^-12, where HF's softplus (log1p) does not: with A = exp(A_log) up to
// 139 that left exp(g) = 1 instead of 1 - A e. -DNO_LOG1P drops c (A/B).
static inline float64 softplus(float64 x) {
    float64 e = EXPD(-v_f32_abs_b(x));
    float64 u = e + 1.f;
#ifdef NO_LOG1P
    float64 l = v_log_f32(u);
#else
    float64 l = v_log_f32(u) + (e - (u - 1.f));
#endif
    float64 sp = v_f32_max_b(x, 0.f) + l;
    return v_f32_sel_grt_f32_b(x, 20.f, x, sp);     // x > 20 ? x : max(x, 0) + log1p(exp(-|x|))  (= log(1 + exp(x)))
}
#define EXPA(a) EXPD(a)
#define EXPG(g) ({ float64 _g = (g); v_f32_sel_less_f32_b(_g, -87.f, 0.f, EXPD(_g)); })
#endif
#endif
