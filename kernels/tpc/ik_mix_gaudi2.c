// gaudium_ik_mix: the block attention residual of an Inkling 2 layer. A row's input is a softmax mix, by learned queries, of the
// earlier block states and of the row's partial block state:
//   n_i   = x_i rsqrt(mean(x_i^2) + eps)                      each source normalised without a weight, in f32
//   a_ij  = softmax over the sources i of (q_j . n_i) / sqrt(H)          (the order of the sources does not matter)
//   out_j = sum_i a_ij n_i
// Sources: the first ns of the four state inputs, then the partial state. ns and the bypass flag come from a small device tensor,
// so one recipe serves every layer of a kind (a layer is bound to its own control words at launch).
//  in0..3 s0..s3 bf16 {H, T}   the block states (inputs beyond ns are not read; bind any tensor of the shape)
//  in4 part   bf16 {H, T}  (-DPF32: f32 {H, T}, split layout)   the partial state
//  in5 query  f32  {H, NQ}  split layout
//  in6 ctl    i32  {8}: [0] ns (0..4), [1] bypass (1: out_0 = the partial state as it is; the first layer has no mix),
//                         [2] opens (-DPF32 only: the layer opened a block, so its input xs is one more block state)
//  in7 xs     bf16 {H, T}  (-DPF32 only) the layer's input
//  out0 out   f32  {H, T, NQ}  split layout
//  The default build is the mix in front of the attention (and the final and message mixes): it honours bypass. The -DPF32 build is
//  the mix in front of the experts: its partial state is the f32 residual stream, it never bypasses, and it reads one control tensor
//  with the attention mix (ns is the count before the layer; a layer that opens a block adds its own input).
//  index space {T}: one member = one row.   H <= 24 blocks of 128, NQ <= 4.   scalars: eps (f32 bits), scale (f32 bits of H^-1/2)
//  -DNORM builds (Direct only, one query): also the norm that follows (ik_norm_gaudi2.c), with the same arithmetic:
//      one more input before the output, w bf16 {H};  out0 y bf16 {H, T};  one more scalar, the norm's eps (f32 bits).
#include "ik_common.h"
#include "mg_sigmoid.h"
#ifdef NORM
#define NARG tensor w,
#define NSCALAR , int neps_bits
#else
#define NARG
#define NSCALAR
#endif
#define NEG (-1.0e30f)
#define MAXB 24                  // blocks of 128 channels in local memory
#define ON(i_) ((i_) < ns || (i_) == 4 || ((i_) == 5 && extra))
#ifdef PF32
#define LDPART(c0_, t_) LDF2(part, c0_, t_, 0)
#else
#define LDPART(c0_, t_) LDB2(part, c0_, t_)
#endif
// source i's sum of squares and its dot products with the queries, each as one vector still to be summed over its lanes
// (query 0 in the same walk as the squares: most mixes have one)
#define QMAC(j_, b_, a_, x_) a_ = MAC2(x_, Q[2 * ((j_) * NB + (b_))], Q[2 * ((j_) * NB + (b_)) + 1], a_);
#define ACC1(i_) { int5 _c = {0, t, 0, 0, 0}; float128 _s0, _s1, _d0, _d1; _s0.v1 = 0.f; _s0.v2 = 0.f; _s1 = _s0; _d0 = _s0; _d1 = _s0; \
    { int b = 0; for (; b + 2 <= NB; b += 2) { const float128 _x = LD(_c), _y = LD(_c); _s0 = MAC2(_x, _x.v1, _x.v2, _s0); _s1 = MAC2(_y, _y.v1, _y.v2, _s1); QMAC(0, b, _d0, _x) QMAC(0, b + 1, _d1, _y) } \
      if (b < NB) { const float128 _x = LD(_c); _s0 = MAC2(_x, _x.v1, _x.v2, _s0); QMAC(0, b, _d0, _x) } } \
    SS[i_] = SUM4(_s0, _s1); D[4 * (i_)] = SUM4(_d0, _d1); \
    for (int j = 1; j < NQ; ++j) { _c[0] = 0; SUM_BLOCKS(_e0, _e1, TERM_D) D[4 * (i_) + j] = SUM4(_e0, _e1); } }
#define TERM_D(b_, a_) { const float128 _x = LD(_c); QMAC(j, b_, a_, _x) }
// source i's share of row j of the result
#define ACC2(i_) { const float64 _d = D[4 * (i_) + j]; int5 _c = {0, t, 0, 0, 0}; \
    _Pragma("unroll 6") for (int b = 0; b < NB; ++b) { float128 _o; _o.v1 = O[2 * b]; _o.v2 = O[2 * b + 1]; _o = MAC2(LD(_c), _d, _d, _o); O[2 * b] = _o.v1; O[2 * b + 1] = _o.v2; } }
#define LD0(c_) NEXTB(s0, c_)
#define LD1(c_) NEXTB(s1, c_)
#define LD2(c_) NEXTB(s2, c_)
#define LD3(c_) NEXTB(s3, c_)
#define LD5(c_) NEXTB(xs, c_)
#ifdef PF32
#define LD4(c_) NEXTF(part, c_)
#else
#define LD4(c_) NEXTB(part, c_)
#endif

#ifdef PF32
void main(tensor s0, tensor s1, tensor s2, tensor s3, tensor part, tensor query, tensor ctl, tensor xs, NARG tensor out, int eps_bits, int scale_bits NSCALAR)
#else
void main(tensor s0, tensor s1, tensor s2, tensor s3, tensor part, tensor query, tensor ctl, NARG tensor out, int eps_bits, int scale_bits NSCALAR)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
#ifdef NORM
    const int H = get_dim_size(out, 0), NB = H / 128, NQ = 1;
    const float neps = *(float*)&neps_bits;
#else
    const int H = get_dim_size(out, 0), NB = H / 128, NQ = get_dim_size(out, 2);
#endif
    const float eps = *(float*)&eps_bits, scale = *(float*)&scale_bits, invh = 1.0f / (float)H;
    int5 zc = {0, 0, 0, 0, 0};
    const int ns = s_i32_ld_g(gen_addr(zc, ctl));
#ifdef PF32
    zc[0] = 2;
    const int bypass = 0, extra = s_i32_ld_g(gen_addr(zc, ctl)) ? 1 : 0;
#else
    zc[0] = 1;
    const int bypass = s_i32_ld_g(gen_addr(zc, ctl)), extra = 0;
#endif
    // sources: 0..3 the block states, 4 the partial state, 5 the layer's input (when it opened a block)
    float64 SS[6], D[24], R[6], SC[6], Q[8 * MAXB], O[2 * MAXB];
    for (int j = 0; j < NQ; ++j)
        for (int b = 0; b < NB; ++b) { const float128 q = LDF2(query, 128 * b, j, 0); Q[2 * (j * NB + b)] = q.v1; Q[2 * (j * NB + b) + 1] = q.v2; }
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
#ifndef NORM
        if (bypass) {
            for (int b = 0; b < NB; ++b) { const float128 x = LDPART(128 * b, t); STF2(128 * b, t, 0, out, x) }
            continue;
        }
#endif
        for (int i = 0; i < 6; ++i) SS[i] = 0.f;
        for (int i = 0; i < 24; ++i) D[i] = 0.f;
#define LD LD0
        if (ns > 0) ACC1(0)
#undef LD
#define LD LD1
        if (ns > 1) ACC1(1)
#undef LD
#define LD LD2
        if (ns > 2) ACC1(2)
#undef LD
#define LD LD3
        if (ns > 3) ACC1(3)
#undef LD
#define LD LD4
        ACC1(4)
#undef LD
#ifdef PF32
#define LD LD5
        if (extra) ACC1(5)
#undef LD
#endif
        // a source's 1 / rms (of a source that takes no part: any finite number)
#pragma unroll
        for (int i = 0; i < 6; ++i) R[i] = ik_rsqrt(MAC1(REDUCE64(SS[i], P8, P4, P2, P1), invh, (float64)eps));
        for (int j = 0; j < NQ; ++j) {
            float64 m = NEG;
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const float64 x = REDUCE64(D[4 * i + j], P8, P4, P2, P1) * R[i] * scale;
                SC[i] = v_f32_mov_b(x, 0, (float64)NEG, ON(i), 0);
                m = v_f32_max_b(m, SC[i]);
            }
            float64 S = 0.f;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                float128 d; d.v1 = v_f32_max_b(SC[2 * i] - m, -87.0f); d.v2 = v_f32_max_b(SC[2 * i + 1] - m, -87.0f);
                d = mg_exp(d);
                d.v1 = v_f32_mov_b(d.v1, 0, (float64)0.f, ON(2 * i), 0); d.v2 = v_f32_mov_b(d.v2, 0, (float64)0.f, ON(2 * i + 1), 0);
                SC[2 * i] = d.v1; SC[2 * i + 1] = d.v2;
                S = S + d.v1; S = S + d.v2;
            }
            const float64 inv = ik_recip(S);
            // the dot products of query j have been used: their places take the sources' coefficients
#pragma unroll
            for (int i = 0; i < 6; ++i) D[4 * i + j] = SC[i] * inv * R[i];
            for (int b = 0; b < 2 * NB; ++b) O[b] = 0.f;
#define LD LD0
            if (ns > 0) ACC2(0)
#undef LD
#define LD LD1
            if (ns > 1) ACC2(1)
#undef LD
#define LD LD2
            if (ns > 2) ACC2(2)
#undef LD
#define LD LD3
            if (ns > 3) ACC2(3)
#undef LD
#define LD LD4
            ACC2(4)
#undef LD
#ifdef PF32
#define LD LD5
            if (extra) ACC2(5)
#undef LD
#endif
#ifndef NORM
#pragma unroll 4
            for (int b = 0; b < NB; ++b) { float128 o; o.v1 = O[2 * b]; o.v2 = O[2 * b + 1]; STF2(128 * b, t, j, out, o) }
#endif
        }
#ifdef NORM
        if (bypass) for (int b = 0; b < NB; ++b) { const float128 x = LDPART(128 * b, t); O[2 * b] = x.v1; O[2 * b + 1] = x.v2; }
#define TERM_O(b_, a_) { float128 _x; _x.v1 = O[2 * (b_)]; _x.v2 = O[2 * (b_) + 1]; a_ = MAC2(_x, _x.v1, _x.v2, a_); }
        SUM_BLOCKS(a0, a1, TERM_O)
        const float64 nr = ik_rsqrt(MAC1(REDUCE64(SUM4(a0, a1), P8, P4, P2, P1), invh, (float64)neps));
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const float128 g = LDB2(w, 128 * b, 0);
            float128 o; o.v1 = O[2 * b]; o.v2 = O[2 * b + 1];
            o = MUL2(MUL2(o, nr, nr), g.v1, g.v2);
            STB2(128 * b, t, out, o)
        }
#endif
    }
}
