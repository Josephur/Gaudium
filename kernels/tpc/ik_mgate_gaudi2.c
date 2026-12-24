// gaudium_ik_mgate: an Inkling 2 message gate. With the two gate rows f (forget) and g (gain) of the low-rank projection,
//   out = (1 - tanh(f)) h + tanh(g) m
//  in0 h f32 {H, T, NQH} split layout (slice jh)   in1 m f32 {H, T, NQM} split layout (slice jm)
//  in2 fg {2 H, T}: channels [0, H) = f, [H, 2 H) = g.
//      default build: bf16, the checkpoint's channel order.   -DFG_F32: f32, split layout (the loader stores the projection's
//      rows in that order), whole or in blocks {W, T, 2 H / W}
//  out0 out f32 {H, T} split layout.   index space {H / 128, T}.   scalars: jh, jm
//  -DNORM build (Direct only): also the norm that follows (ik_norm_gaudi2.c), with the same arithmetic:
//      in3 w bf16 {H};  out0 y bf16 {H, T}.   index space {T}.   one more scalar, the norm's eps (f32 bits)
//      The gated row stays in local memory between its sum of squares and the result: H <= 40 blocks of 128.
#include "ik_common.h"
#include "mg_sigmoid.h"
// fg may come in blocks of channels, {W, T, 2 H / W}: channel c is channel c mod W of block c / W. A run of RUN channels stays inside
// one block for f and one for g. RUN divides H, and it is H or divides W and is a multiple of 256 (the host checks it).
#define RUN_OF(H_, W_) ((H_) % (W_) ? (H_) % (W_) : s_i32_min(H_, W_))
#define FG_AT(name_, c0_, t_) int5 name_ = {0, (t_), 0, 0, 0}; { int _c = (c0_), _s = 0; while (_c >= FW) { _c -= FW; ++_s; } name_[0] = _c; name_[2] = _s; }
#ifdef FG_F32
#define NEXTFG(c_) NEXTF(fg, c_)
#define FG(c_) ({ int5 _q = c_; NEXTF(fg, _q); })
#else
#define NEXTFG(c_) NEXTB(fg, c_)
#define FG(c_) ({ int5 _q = c_; NEXTB(fg, _q); })
#endif
// sigmoid(k x), k = 2 or -2. The gates are 1 - tanh f = 2 sigmoid(-2 f) and tanh g = 2 sigmoid(2 g) - 1, to the absolute accuracy of f32
// (they weigh rows that are added up).
static inline float128 sig2(const float128 x, const float k)
{
    const float128 y = MUL2(x, k, k);
    float128 d;
    d.v1 = v_f32_abs_b(y.v1, 0, 0, 1, 0); d.v2 = v_f32_abs_b(y.v2, 0, 0, 1, 0);
    d = MUL2(d, -1.0f, -1.0f);
    d.v1 = v_f32_max_b(d.v1, -87.0f); d.v2 = v_f32_max_b(d.v2, -87.0f);
    return mg_sigmoid_at(d, y);
}
// the gated block of 128 channels: (1 - tanh f) h + tanh(g) m
static inline float128 gated(const float128 h, const float128 m, const float128 f, const float128 g)
{
    const float128 f2 = MUL2(sig2(f, -2.0f), 2.0f, 2.0f), g2 = ADD2(MUL2(sig2(g, 2.0f), 2.0f, 2.0f), -1.0f, -1.0f);
    return MAC2(g2, m.v1, m.v2, MUL2(f2, h.v1, h.v2));
}

#ifdef NORM
#define MAXB 40   // blocks of 128 channels in local memory
void main(tensor h, tensor m, tensor fg, tensor w, tensor out, int jh, int jm, int eps_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int H = get_dim_size(out, 0), NB = H / 128, FW = get_dim_size(fg, 0), RUN = RUN_OF(H, FW) / 128;
    const float eps = *(float*)&eps_bits, invh = 1.0f / (float)H;
    float64 V[2 * MAXB];
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        float128 a0, a1;
        a0.v1 = 0.f; a0.v2 = 0.f; a1 = a0;
        int5 ch = {0, t, jh, 0, 0}, cm = {0, t, jm, 0, 0};
        // (the even and the odd blocks in sums of their own, as SUM_BLOCKS)
#define TERM(b_, a_) { const float128 _h = NEXTF(h, ch), _m = NEXTF(m, cm), _f = NEXTFG(cf), _g = NEXTFG(cg), v = gated(_h, _m, _f, _g); \
            V[2 * (b_)] = v.v1; V[2 * (b_) + 1] = v.v2; a_ = MAC2(v, v.v1, v.v2, a_); }
        for (int b0 = 0; b0 < NB; b0 += RUN) {
            FG_AT(cf, 128 * b0, t)
            FG_AT(cg, H + 128 * b0, t)
            int b = b0;
            for (; b + 2 <= b0 + RUN; b += 2) { TERM(b, a0) TERM(b + 1, a1) }
            if (b < b0 + RUN) { TERM(b, a0) }
        }
        const float64 r = ik_rsqrt(MAC1(REDUCE64(SUM4(a0, a1), P8, P4, P2, P1), invh, (float64)eps));
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 g = LDB2(w, 128 * b, 0);
            float128 v; v.v1 = V[2 * b]; v.v2 = V[2 * b + 1];
            const float128 o = MUL2(MUL2(v, r, r), g.v1, g.v2);
            STB2(128 * b, t, out, o)
        }
    }
}
#else
void main(tensor h, tensor m, tensor fg, tensor out, int jh, int jm)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H = get_dim_size(out, 0), FW = get_dim_size(fg, 0);
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        FG_AT(cf, 128 * b, 0)
        FG_AT(cg, H + 128 * b, 0)
#pragma unroll 2
        for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
            cf[1] = t; cg[1] = t;
            const float128 _h = LDF2(h, 128 * b, t, jh), _m = LDF2(m, 128 * b, t, jm), _f = FG(cf), _g = FG(cg), o = gated(_h, _m, _f, _g);
            STF2(128 * b, t, 0, out, o)
        }
    }
}
#endif
