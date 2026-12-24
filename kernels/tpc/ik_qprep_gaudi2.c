// gaudium_ik_qprep: the query side of an Inkling 2 attention layer for T rows.
//   query heads (NH = NKV GQ, 128 channels):  q = bf16( clip( q w_q , thr_q ) ) [ bf16( . tau(pos) ) in the global layers ]
//   relative states (NH heads of 16 values):   r = bf16( clip( r w_r , thr_r ) ) [ bf16( . tau(pos) ) ]
//   clip(x, thr) = x min(1, thr / |x|) over the head's values;  tau = 1 + alpha log(max((pos + 1) / floor, 1)), a table
// There is no rotary position code in this family: position enters through the relative states, tau and the short convolutions.
//  in0 qx  bf16 {QW, T}: channels [0, 128 NH) the query projection, [roff, roff + 16 NH) the relative-state projection
//  in1 qsc f32 {128, NH} split layout    in2 rsc f32 {128, NH / 8} split layout (a block of 128 = 8 heads of 16)
//  in3 tau f32 {Lpos}                    in4 cursor i32 {1}
//  out0 qb bf16 {128, GQ T, NKV nch}: row hl T + t of batch ch NKV + g holds query head GQ g + hl (written once per chunk ch)
//  out1 rs bf16 {128, (NH / 8) T}: row grp T + t holds the relative states of heads 8 grp .. 8 grp + 7 at channels 16 h' + c
//  A head's 16 relative values sit at 8 even and 8 odd positions of the block: after the converting load they are an aligned group of
//  8 lanes in v1 and the same group in v2, so the head's sum of squares is REDUCE8 of v1^2 + v2^2.
//  index space {NH + NH / 8}: the query heads, then the groups of relative states;  -DHEADS (Direct): {(NH + NH / 8) T}, their rows.
//  scalars: T, coff, nch, NKV, GQ, roff, logscale (1: multiply by tau), thr_q (f32 bits), thr_r (f32 bits)
#include "ik_common.h"
// Row t_ of item h_ : its clipped (and scaled) block. Q_ is a constant, so every use of it is straight-line code.
#define ROW(Q_, LOG_, h_, t_) ({ float128 _a = LDB2(qx, ((Q_) ? 0 : roff) + 128 * (h_), t_); \
    _a = MUL2(_a, w.v1, w.v2); \
    const float128 _s = MUL2(_a, _a.v1, _a.v2); \
    const float64 _q = _s.v1 + _s.v2; \
    const float64 _n = v_f32_max_b((Q_) ? REDUCE64(_q, P8, P4, P2, P1) : REDUCE8(_q, P4, P2, P1), 1.0e-30f); \
    const float64 _f = v_f32_min_b(ik_rsqrt(_n) * ((Q_) ? thrq : thrr), 1.0f); \
    _a = MUL2(_a, _f, _f); \
    if (LOG_) { const int5 _tc = {cur + (t_), 0, 0, 0, 0}; const float _tv = s_f32_ld_g(gen_addr(_tc, tau)); _a = MUL2(RBF2(_a), _tv, _tv); } \
    _a; })
// Rows t0 .. t1 - 1 of item h, eight at a time while there are eight; ROWS1 one at a time (a store loop in the body: nothing to
// interleave).
#define ROWS(Q_, LOG_, STORE_) { int t = t0; \
    for (; t + 8 <= t1; t += 8) { _Pragma("unroll") for (int k = 0; k < 8; ++k) { const float128 o = ROW(Q_, LOG_, h, t + k); STORE_(o, t + k) } } \
    for (; t < t1; ++t) { const float128 o = ROW(Q_, LOG_, h, t); STORE_(o, t) } }
#define ROWS1(Q_, LOG_, STORE_) { for (int t = t0; t < t1; ++t) { const float128 o = ROW(Q_, LOG_, h, t); STORE_(o, t) } }
#ifdef KV8
#define PUTQ(o_, t_) { const minifloat256 _b = PACK8_128((o_).v1 * qmul, (o_).v2 * qmul); \
    for (int ch = 0; ch < nch; ++ch) { const int5 _o = {0, row0 + (t_), ch * NKV + g, 0, 0}; v_f8_st_tnsr(_o, qb, _b); } }
#define PUTQ1(o_, t_) { const int5 _o = {0, row0 + (t_), g, 0, 0}; v_f8_st_tnsr(_o, qb, PACK8_128((o_).v1 * qmul, (o_).v2 * qmul)); }
#else
#define PUTQ(o_, t_) { const bfloat128 _b = v_convert_f32_to_bf16_all_b(o_); \
    for (int ch = 0; ch < nch; ++ch) { const int5 _o = {0, row0 + (t_), ch * NKV + g, 0, 0}; v_bf16_st_tnsr(_o, qb, _b); } }
#define PUTQ1(o_, t_) { const int5 _o = {0, row0 + (t_), g, 0, 0}; v_bf16_st_tnsr(_o, qb, v_convert_f32_to_bf16_all_b(o_)); }
#endif
#define PUTR(o_, t_) STB2(0, h * T + (t_), rs, o_)

#ifdef KV8
void main(tensor qx, tensor qsc, tensor rsc, tensor tau, tensor cursor, tensor qb, tensor rs,
          int T, int coff, int nch, int NKV, int GQ, int roff, int logscale, int thrq_bits, int thrr_bits, int qmul_bits)
#else
void main(tensor qx, tensor qsc, tensor rsc, tensor tau, tensor cursor, tensor qb, tensor rs,
          int T, int coff, int nch, int NKV, int GQ, int roff, int logscale, int thrq_bits, int thrr_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int NH = NKV * GQ;
    const float thrq = *(float*)&thrq_bits, thrr = *(float*)&thrr_bits;
#ifdef KV8
    const float64 qmul = *(float*)&qmul_bits;
#endif
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    IK_RUNS(i, t0, left, T)
    for (; left > 0; ++i, t0 = 0) {
        const int t1 = s_i32_min(T, t0 + left);
        left -= t1 - t0;
        if (i < NH) {
            const int h = i, g = h / GQ, row0 = (h - g * GQ) * T;
            const float128 w = LDF2(qsc, 0, h, 0);
            if (nch > 1) { if (logscale) ROWS1(1, 1, PUTQ) else ROWS1(1, 0, PUTQ) }
            else { if (logscale) ROWS(1, 1, PUTQ1) else ROWS(1, 0, PUTQ1) }
        } else {
            const int h = i - NH;
            const float128 w = LDF2(rsc, 0, h, 0);
            if (logscale) ROWS(0, 1, PUTR) else ROWS(0, 0, PUTR)
        }
    }
}
