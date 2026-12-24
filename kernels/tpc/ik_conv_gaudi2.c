// gaudium_ik_conv: the short causal convolution after the attention and after the experts of an Inkling 2 layer, with its residual:
//   y[t] = bf16( ( sum over lag < KW of w[lag] x[pos - lag]  +  x[pos] ) / sqrt(KW + 1) )   rows before position 0 are zero
// The rows come from a ring by position (gaudium_ik_save wrote the rows of this pass there; earlier passes wrote the ones before).
//  in0 ring bf16 {H, RC}   in1 cw f32 {H, KW} split layout, column = lag (0 = the row itself)
//  default build (after the attention):
//      in2 xin bf16 {H, T} the layer's input, in3 ctl i32 {8}: [2] boundary (1: the layer opens a block), in4 cursor i32 {1}
//      out0 out f32 {H, T} split layout = y  (+ xin when the layer does not open a block)
//  -DMLP build (after the experts):
//      in2 res f32 {H, T} split layout, in3 cursor i32 {1}
//      out0 out bf16 {H, T} = bf16(res + y)
//  index space {H / 128, T}.   scalars: coff, isd (f32 bits of 1 / sqrt(KW + 1))
//
//  -DSAVE builds (Direct only) also do the launch before them, with the same arithmetic: they write the pass's rows into the ring
//  (gaudium_ik_save) and take those rows from their source, so a pass reads only earlier passes' rows from the ring. The ring is an
//  operand they read and write, the first output:
//      after the attention:  in0 x bf16 {H, T}, in1 cw, in2 xin, in3 ctl, in4 cursor;  out0 ring, out1 out
//      -DMLP:                in0 x bf16 {H, T}, in1 cw, in2 res, in3 cursor;            out0 ring, out1 out
#include "ik_common.h"
// The row `lag_` before row t_ of the pass, at position pos_: of the pass itself in the -DSAVE builds, else from the ring.
#ifdef SAVE
#define RAW(t_, pos_, lag_) (((lag_) <= (t_)) ? LDB2(x, c0, (t_) - (lag_)) : LDB2(ring, c0, ((pos_) - (lag_)) & M1))
#define KEEP(t_) { const int5 _x = {c0, (t_), 0, 0, 0}, _s = {c0, (cur + (t_)) & M1, 0, 0, 0}; v_bf16_st_tnsr(_s, ring, v_bf16_ld_tnsr_b(_x, x)); }
#else
#define RAW(t_, pos_, lag_) LDB2(ring, c0, ((pos_) - (lag_)) & M1)
#define KEEP(t_)
#endif
#define LAG(t_, pos_, lag_, acc_) { const float128 _x = RAW(t_, pos_, lag_); acc_ = MAC2(_x, W[2 * (lag_)], W[2 * (lag_) + 1], acc_); }
// The convolution of row t_: all KW lags in order. CONV4 is CONV for four lags at a position that has them all.
#define CONV4(t_) ({ const int _pos = cur + (t_); const float128 _x0 = RAW(t_, _pos, 0); float128 _a = MUL2(_x0, W[0], W[1]); \
    LAG(t_, _pos, 1, _a) LAG(t_, _pos, 2, _a) LAG(t_, _pos, 3, _a) ADD2(_a, _x0.v1, _x0.v2); })
#define CONV(t_) ({ const int _pos = cur + (t_); const float128 _x0 = RAW(t_, _pos, 0); float128 _a = MUL2(_x0, W[0], W[1]); \
    for (int _l = 1; _l < KW && _l <= _pos; ++_l) LAG(t_, _pos, _l, _a) \
    ADD2(_a, _x0.v1, _x0.v2); })
// the convolution's result is a bf16 value in the reference (its module returns the layer's dtype)
#ifdef MLP
#define ROW(CONV_, t_) { KEEP(t_) const float128 _y = RBF2(MUL2(CONV_(t_), isd, isd)), _r = LDF2(res, c0, t_, 0); const float128 _o = ADD2(_y, _r.v1, _r.v2); STB2(c0, t_, out, _o) }
#else
#define ROW(CONV_, t_) { KEEP(t_) float128 _y = RBF2(MUL2(CONV_(t_), isd, isd)); \
    if (!boundary) { const float128 _i = LDB2(xin, c0, t_); _y = ADD2(_y, _i.v1, _i.v2); } STF2(c0, t_, 0, out, _y) }
#endif
#ifdef SAVE
#ifdef MLP
void main(tensor x, tensor cw, tensor res, tensor cursor, tensor ring, tensor out, int coff, int isd_bits)
#else
void main(tensor x, tensor cw, tensor xin, tensor ctl, tensor cursor, tensor ring, tensor out, int coff, int isd_bits)
#endif
#elif defined(MLP)
void main(tensor ring, tensor cw, tensor res, tensor cursor, tensor out, int coff, int isd_bits)
#else
void main(tensor ring, tensor cw, tensor xin, tensor ctl, tensor cursor, tensor out, int coff, int isd_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int M1 = get_dim_size(ring, 1) - 1, KW = get_dim_size(cw, 1);
    const float isd = *(float*)&isd_bits;
#ifndef MLP
    zc[0] = 2;
    const int boundary = s_i32_ld_g(gen_addr(zc, ctl));
#endif
    const int t1 = idx[1] + isz[1];
    float64 W[16];   // the block's taps, at most 8 lags
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        const int c0 = 128 * b;
        for (int l = 0; l < KW; ++l) { const float128 w = LDF2(cw, c0, l, 0); W[2 * l] = w.v1; W[2 * l + 1] = w.v2; }
        // four rows at a time where every lag exists
        for (int t = idx[1]; t < t1;) {
            if (KW == 4 && t + 4 <= t1 && cur + t >= KW - 1) {
#pragma unroll
                for (int k = 0; k < 4; ++k) ROW(CONV4, t + k)
                t += 4;
            } else { ROW(CONV, t) ++t; }
        }
    }
}
