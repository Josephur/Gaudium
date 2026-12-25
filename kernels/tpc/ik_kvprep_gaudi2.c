// gaudium_ik_kvprep: the key / value side of an Inkling 2 attention layer for T rows: the short causal convolution over the projected
// rows, then the key clip or the value norm, and the write into the layer's ring or cache.
//   c[t] = bf16( ( sum over lag < KW of (w[lag] + d[t, lag]) x[pos - lag]  +  x[pos] ) * isd )     rows before position 0 are zero
//          w: a tap per channel; d: a tap per head and row, projected from the row (global layers only; isd = 1 / sqrt(2 KW + 1)
//          there, 1 / sqrt(KW + 1) in the sliding layers)
//   K = bf16( c min(1, thr / |c|) )                   V = bf16( c rsqrt(mean(c^2) + 1e-6) )         per head of 128 channels
// The projected rows come from rings by position (gaudium_ik_save).
//  in0 kraw bf16 {128 NKV, RC}   in1 vraw bf16 {128 NKV, RC}
//  in2 kx bf16 {KW_, T}, in3 vx bf16 {KW_, T}: channels [doff, doff + KW NKV) hold the row's taps d (head g, lag l at doff + KW g + l);
//      read only when dyn is set
//  in4 kcw f32 {128 NKV, KW} split layout   in5 vcw f32 {128 NKV, KW} split layout (column = lag)   in6 cursor i32 {1}
//  out0 kcache bf16 {128, C, NKV nch}   out1 vcache bf16 {128, C, NKV nch}, or {128 NKV, C, nch}: a chunk's rows hold every value head
//      ring == 0: nch chunks of C positions, chunk-major batch b = ch NKV + g, position pos -> {pos % C, (pos / C) NKV + g}
//      ring == 1: one chunk of C slots (a power of two), position pos -> slot pos & (C - 1)
//      The value rows are stored in the interleaved row order VPERM inside each block of 128 rows (the softmax kernel's P pairs them so).
//  index space {2 NKV}: the key heads, then the value heads;  -DHEADS (Direct): {2 NKV T}, their rows.   C is a power of two.
//  scalars: T, coff, C, NKV, ring, dyn, doff, isd (f32 bits), thr (f32 bits)
//  -DSAVE build (Direct only): also the two launches before it (gaudium_ik_save of the key and of the value rows): it writes the
//      pass's rows into the rings and takes them from kx / vx, so it reads only earlier passes' rows from the rings, which are its
//      first two outputs:  in0 kx, in1 vx, in2 kcw, in3 vcw, in4 cursor;  out0 kraw, out1 vraw, out2 kcache, out3 vcache
#include "ik_common.h"
// The projected row `lag_` before row t_ of the pass, at position pos_ (of the pass itself in the -DSAVE build, else from the ring).
#ifdef SAVE
#define RAW(x_, raw_, t_, pos_, lag_) (((lag_) <= (t_)) ? LDB2(x_, c0, (t_) - (lag_)) : LDB2(raw_, c0, ((pos_) - (lag_)) & M1))
#else
#define RAW(x_, raw_, t_, pos_, lag_) LDB2(raw_, c0, ((pos_) - (lag_)) & M1)
#endif
#define TAP(DYN_, x_, t_, lag_) ({ float128 _w; _w.v1 = W[2 * (lag_)]; _w.v2 = W[2 * (lag_) + 1]; \
    if (DYN_) { const int5 _dc = {doff + KW * g + (lag_), (t_), 0, 0, 0}; const float _d = s_convert_bf16_to_f32(s_bf16_ld_g(gen_addr(_dc, x_))); _w = ADD2(_w, _d, _d); } _w; })
#define LAG(DYN_, x_, raw_, t_, pos_, lag_, acc_) { const float128 _x = RAW(x_, raw_, t_, pos_, lag_), _w = TAP(DYN_, x_, t_, lag_); acc_ = MAC2(_x, _w.v1, _w.v2, acc_); }
// The convolution of row t_: all KW lags in order, from zero. CONV4 is CONV for four lags at a position that has them all.
// (the row's taps of all heads lie in one block of channels: head g's lags 0, 2 are the even lanes 2 g, 2 g + 1, its lags 1, 3 the odd)
#define LAG4(DYN_, x_, raw_, t_, pos_, lag_, acc_) { const float128 _x = RAW(x_, raw_, t_, pos_, lag_); float128 _w = w##lag_; \
    if (DYN_) { const float64 _d = v_f32_shuffle_b((lag_ & 1) ? _t.v2 : _t.v1, (lag_ & 2) ? pat1 : pat0, 0, (float64)0.f); _w = ADD2(_w, _d, _d); } \
    acc_ = MAC2(_x, _w.v1, _w.v2, acc_); if (lag_ == 0) _x0 = _x; }
#define CONV4(DYN_, x_, raw_, t_) ({ const int _pos = cur + (t_); float128 _x0, _t, _a; _a.v1 = 0.f; _a.v2 = 0.f; \
    if (DYN_) { _t = LDB2(x_, doff, t_); _t.v1 = MOVDG_ALL(_t.v1, 0, 0, 0, 0, _t.v1); _t.v2 = MOVDG_ALL(_t.v2, 0, 0, 0, 0, _t.v2); } \
    LAG4(DYN_, x_, raw_, t_, _pos, 0, _a) LAG4(DYN_, x_, raw_, t_, _pos, 1, _a) LAG4(DYN_, x_, raw_, t_, _pos, 2, _a) LAG4(DYN_, x_, raw_, t_, _pos, 3, _a) \
    ADD2(_a, _x0.v1, _x0.v2); })
#define CONV(DYN_, x_, raw_, t_) ({ const int _pos = cur + (t_); const float128 _x0 = RAW(x_, raw_, t_, _pos, 0), _w0 = TAP(DYN_, x_, t_, 0); \
    float128 _a; _a.v1 = 0.f; _a.v2 = 0.f; _a = MAC2(_x0, _w0.v1, _w0.v2, _a); \
    for (int _l = 1; _l < KW && _l <= _pos; ++_l) LAG(DYN_, x_, raw_, t_, _pos, _l, _a) \
    ADD2(_a, _x0.v1, _x0.v2); })
#define NORMED(K_, sum_) ({ float128 _c = RBF2(MUL2(sum_, isd, isd)); const float128 _s = MUL2(_c, _c.v1, _c.v2); \
    const float64 _n = REDUCE64(_s.v1 + _s.v2, P8, P4, P2, P1); \
    const float64 _f = (K_) ? v_f32_min_b(ik_rsqrt(v_f32_max_b(_n, 1.0e-30f)) * thr, 1.0f) : ik_rsqrt(MAC1(_n, 1.0f / 128.0f, (float64)1.0e-6f)); \
    MUL2(_c, _f, _f); })
#ifdef KV8
#define ROW_AT(K_, pin_) ((K_) ? (pin_) : VPERM8(pin_))
#define PUT(K_, cache_, oc_, v_) { const float64 _m = (K_) ? kmul : vmul; v_f8_st_tnsr(oc_, cache_, PACK8_128((v_).v1 * _m, (v_).v2 * _m)); }
#else
#define ROW_AT(K_, pin_) ((K_) ? (pin_) : VPERM(pin_))
#define PUT(K_, cache_, oc_, v_) v_bf16_st_tnsr(oc_, cache_, v_convert_f32_to_bf16_all_b(v_));
#endif
#ifdef SAVE
#define KEEP(x_, raw_, t_) { const int5 _x = {c0, (t_), 0, 0, 0}, _s = {c0, (cur + (t_)) & M1, 0, 0, 0}; v_bf16_st_tnsr(_s, raw_, v_bf16_ld_tnsr_b(_x, x_)); }
#else
#define KEEP(x_, raw_, t_)
#endif
// where position cur + t_ goes: a ring's slot, or its chunk and the row in it (`log`: C is 2^log)
#define ROW(CONV_, K_, DYN_, x_, raw_, cache_, t_) { KEEP(x_, raw_, t_) \
    const float128 _o = NORMED(K_, CONV_(DYN_, x_, raw_, t_)); \
    const int _p = cur + (t_), _pin = _p & (C - 1); \
    const int5 _oc = {(K_) ? 0 : vc0, ROW_AT(K_, _pin), ring ? ((K_) ? g : vg) : (_p >> log) * ((K_) ? NKV : vn) + ((K_) ? g : vg), 0, 0}; PUT(K_, cache_, _oc, _o) }
// Rows t0 .. t1 - 1 of head g, four at a time where there are four and every lag exists. The -DSAVE build serves a step of one row:
// one at a time.
#ifdef SAVE
#define ROWS(K_, DYN_, x_, raw_, cache_) { for (int t = t0; t < t1; ++t) ROW(CONV, K_, DYN_, x_, raw_, cache_, t) }
#else
#define ROWS(K_, DYN_, x_, raw_, cache_) { for (int t = t0; t < t1;) { \
    if (four && t + 4 <= t1 && cur + t >= KW - 1) { _Pragma("unroll") for (int k = 0; k < 4; ++k) ROW(CONV4, K_, DYN_, x_, raw_, cache_, t + k) t += 4; } \
    else { ROW(CONV, K_, DYN_, x_, raw_, cache_, t) ++t; } } }
#endif

#ifdef SAVE
void main(tensor kx, tensor vx, tensor kcw, tensor vcw, tensor cursor, tensor kraw, tensor vraw, tensor kcache, tensor vcache,
          int T, int coff, int C, int NKV, int ring, int dyn, int doff, int isd_bits, int thr_bits)
#elif defined(KV8)
void main(tensor kraw, tensor vraw, tensor kx, tensor vx, tensor kcw, tensor vcw, tensor cursor, tensor kcache, tensor vcache,
          int T, int coff, int C, int NKV, int ring, int dyn, int doff, int isd_bits, int thr_bits, int kmul_bits, int vmul_bits)
#else
void main(tensor kraw, tensor vraw, tensor kx, tensor vx, tensor kcw, tensor vcw, tensor cursor, tensor kcache, tensor vcache,
          int T, int coff, int C, int NKV, int ring, int dyn, int doff, int isd_bits, int thr_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const float isd = *(float*)&isd_bits, thr = *(float*)&thr_bits;
#ifdef KV8
    const float64 kmul = *(float*)&kmul_bits, vmul = *(float*)&vmul_bits;
#endif
    const int M1 = get_dim_size(kraw, 1) - 1, KW = get_dim_size(kcw, 1);
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int log = s_u32_find_first((unsigned)C, SW_FIND_ONE | SW_LSB);
    const int wide = get_dim_size(vcache, 0) > 128, vn = wide ? 1 : NKV;   // value heads side by side
    const int four = KW == 4 && (doff & 127) == 0 && KW * NKV <= 32;
    float64 W[16];   // the head's taps, at most 8 lags
    IK_RUNS(i, t0, left, T)
    for (; left > 0; ++i, t0 = 0) {
        const int t1 = s_i32_min(T, t0 + left);
        left -= t1 - t0;
        const int is_k = i < NKV, g = is_k ? i : i - NKV, c0 = 128 * g, vc0 = wide ? c0 : 0, vg = wide ? 0 : g;
        for (int l = 0; l < KW; ++l) { const float128 w = is_k ? LDF2(kcw, c0, l, 0) : LDF2(vcw, c0, l, 0); W[2 * l] = w.v1; W[2 * l + 1] = w.v2; }
#define TAPS(l_) float128 w##l_; w##l_.v1 = W[2 * l_]; w##l_.v2 = W[2 * l_ + 1];
        TAPS(0) TAPS(1) TAPS(2) TAPS(3)
        const uchar256 pat0 = LANE_PAT(2 * g), pat1 = LANE_PAT(2 * g + 1);
        if (is_k) { if (dyn) ROWS(1, 1, kx, kraw, kcache) else ROWS(1, 0, kx, kraw, kcache) }
        else { if (dyn) ROWS(0, 1, vx, vraw, vcache) else ROWS(0, 0, vx, vraw, vcache) }
    }
}
