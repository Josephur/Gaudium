#include "attn_shape.h"   // ATT_NKV, ATT_GQ, ATT_NH, ATT_DH, ATT_GATED: compile-time head counts and widths
// gaudium_attn_out: the end of an attention: the row's sum of values divided by its sum of weights, times sigmoid(gate) with
// ATT_GATED, as the input of the output projection, in one pass.
//   out[t, D h + d] = fp8( bf16( part / s bf16(sigmoid(gs gate)) ) cs ), rounded half to even, clipped to +-240
//   out[t, D h + d] =      bf16( part / s bf16(sigmoid(gate)) )                                                         -DBF16
// with part[row, voff g + d] and s = stats[row, 1] of KV head g = h / GQ, head h % GQ and token t, D = ATT_DH. These are the bits of the
// combine of one chunk (attn_combine, nch = 1, also -DVPAIR) followed by the gate of each sub-block (mg_attn_gate_f32, _fp8).
//  in0 part f32 {voff + D or D, R, NKV S}, in1 stats f32 {64, 2, R, NKV S} (its second row, 64 equal lanes), [in gate bf16 {.., T}: that
//  of head h from channel ATT_GATE_AT + D h,] [in sc f32 {64},] out0 out {D NH, T}
//  S sub-blocks of T / S tokens each, R = GQ T / S rows: head h % GQ and token t in row (h % GQ) T / S + t % (T / S) of entry
//  NKV (t / (T / S)) + g. The channels of part come as the matrix engine leaves them, in each 128 the even ones before the odd ones.
//  index space {D NH / 512, T}.  scalars: voff (128: two KV heads of 128 channels side by side in part, 0: an entry each),
//  [gidx, cidx: the slots of gs and cs in sc; gidx only with a gate.]
// A step makes 512 channels: the lookups of the next step run beside the products of this one. The reciprocals of all steps of a box
// come before them.
#include "sigmoid_lut.h"
#ifndef ATT_GATE_AT
#define ATT_GATE_AT 0
#endif
#define VH (ATT_DH >> 7)                // vectors of a head
#define HS (4 / VH)                     // heads of a step
#define UG (ATT_GQ / HS)                // steps of a KV head
#if ATT_GQ % HS
#error "a step takes whole heads of one KV head"
#endif
#define SV (16 / HS)                    // steps whose sums share a vector
#ifndef NV
#define NV 48                           // vectors of reciprocals held (the function tables leave 16 KiB of local memory)
#endif
#if ATT_DH * ATT_NH / 512 > NV
#error "the reciprocals of a row do not fit"
#endif
__local__ float64 IV[NV];
// k / x for a normal x > 0 and a power of two k (its bits in kb): the bits of v_reciprocal_f32 times k, without its cases for 0,
// infinity, NaN and results out of range. 1 / m for m in [1, 2) is a quadratic of the function table; the rest is on the exponent.
static inline float64 rcp_pos(const float64 x, const int64 kb)
{
    const float64 m = v_f32_form_fp_num_ie_b((char256)0, x, x, SW_ADD_BIAS | SW_EXP_IS_NUM, 0, 1, 0);
    const uint64_float64_pair_t at = v_f32_get_lut_entry_and_interval_start_b(m, 16, e_func_variant_default << 13, (uint64_float64_pair_t){0}, 1, 0);
    const float64 d = m - at.v2;
    const float64 c0 = v_f32_lookup_1c(at.v1, e_fp32_rcp, SW_BV32, 0, 1, 0);
    const float64_pair_t c = v_f32_lookup_2c(at.v1, e_fp32_rcp, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64 y = v_f32_mac_b(v_f32_mac_b(c.v2, d, c.v1, 0, 1, 0), d, c0, 0, 1, 0);
    const int64 r = *(const int64*)&y - (*(const int64*)&x & 0x7f800000) + kb;
    return *(const float64*)&r;
}
#if ATT_GATED
#define GATE_ tensor gate,
#define GIDX_ , int gidx
#else
#define GATE_
#define GIDX_
#endif
#ifdef BF16
#define ST(c_, i_, j_) { int5 _c = c_; v_bf16_st_tnsr(_c, out, o##i_); _c[0] += 128; v_bf16_st_tnsr(_c, out, o##j_); }
#endif
#if defined(BF16) && !defined(SCALED_BF16)
void main(tensor part, tensor stats, GATE_ tensor out, int voff)
#else
#ifndef BF16
#define ST(c_, i_, j_) { bfloat256 q; q.v1 = o##i_; q.v2 = o##j_; \
    v_f8_st_tnsr(c_, out, convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }
#endif
void main(tensor part, tensor stats, GATE_ tensor sc, tensor out, int voff GIDX_, int cidx)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    float gs = 1.0f, cs = 1.0f;
#if !defined(BF16) || defined(SCALED_BF16)
    const int5 cc_ = {cidx, 0, 0, 0, 0};
    cs = s_f32_ld_g(gen_addr(cc_, sc));
#if ATT_GATED
    const int5 gc_ = {gidx, 0, 0, 0, 0};
    gs = s_f32_ld_g(gen_addr(gc_, sc));
#endif
#endif
#if ATT_GATED
    const float64 hf = gs * 0.5f;
    const bfloat128 h_v = v_convert_f32_to_bf16_all_b(sig_pair(hf, hf));
    cs = cs * 0.5f;                                        // SIG_W is twice the sigmoid
    bfloat128 m0, m1, m2, m3;
    float128 r0, r1, r2, r3;
#define GLD(i_) _c[0] = ATT_GATE_AT + u * 512 + 128 * i_; const bfloat128 g##i_ = v_bf16_ld_tnsr_b(_c, gate);
#define LOOKUPS GLD(0) GLD(1) GLD(2) GLD(3)
#define LOOKED SIG_A(0, g0, h_v) SIG_A(1, g1, h_v) SIG_A(2, g2, h_v) SIG_A(3, g3, h_v) \
        SIG_SIGN(0, g0) SIG_SIGN(1, g1) SIG_SIGN(2, g2) SIG_SIGN(3, g3)
#define ROW(i_, s_) const float128 w##i_ = SIG_W(i_); \
    const bfloat128 o##i_ = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(v_f32_mul_x2_b(p##i_, s_, s_), w##i_.v1, w##i_.v2));
#else
#define LOOKUPS
#define LOOKED
#define ROW(i_, s_) const bfloat128 o##i_ = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(p##i_, s_, s_));
#endif
    const int64 kexp = *(const int*)&cs;
    const int sub = get_dim_size(part, 1) / ATT_GQ;        // rows of a sub-block
    const int u0 = idx[0], u1 = idx[0] + isz[0], un = isz[0], qe = ATT_GQ * sub;
    const int kv0 = u0 / UG, q0 = (u0 - kv0 * UG) * HS * sub;
    const uint64 lane = read_lane_id_4b_b() & 15, lk = lane & (HS - 1), lq = lane >> (HS == 4 ? 2 : 1);
    const int64 LK = *(const int64*)&lk, LQ = *(const int64*)&lq;  // the head and the step of a lane
    const int cap = NV / un * SV;                          // tokens whose reciprocals fit
    int5 c;
// to the next step
#define NEXT { ++u; q += HS * sub; { const int _e = q == qe; q = _e ? 0 : q; kv += _e; } \
        const int _w = u == u1; u = _w ? u0 : u; q = _w ? q0 : q; kv = _w ? kv0 : kv; t += _w; lt += _w; \
        { const int _e = lt == sub; lt = _e ? 0 : lt; sb += _e; } }
#define START int u = u0, t = t0, sb = sb0, lt = lt0, kv = kv0, q = q0;
    for (int t0 = idx[1]; t0 < idx[1] + isz[1]; t0 += cap) {
        const int t1 = t0 + cap < idx[1] + isz[1] ? t0 + cap : idx[1] + isz[1];
        const int tn = t1 - t0, n = un * tn, sb0 = t0 / sub, lt0 = t0 - sb0 * sub;
        // the reciprocals first: the tables of 1 / x and of tanh do not fit in the function cache together, and a miss costs as
        // much as a step. A vector holds those of SV tokens and the HS heads of a step.
        for (int v = 0, y = 0; y < tn; y += SV) {
#define PLACE(i_) int y##i_ = t0 + (y + i_ < tn ? y + i_ : tn - 1), b##i_ = y##i_ / sub; y##i_ -= b##i_ * sub; b##i_ *= ATT_NKV;
            PLACE(0) PLACE(1) PLACE(2) PLACE(3)
#if SV == 8
            PLACE(4) PLACE(5) PLACE(6) PLACE(7)
#endif
            int kv = kv0, q = q0;
#pragma nounroll
            for (const int ve = v + un; v < ve; ++v) {
#define SUM(x_) const float64 x_ = v_f32_ld_tnsr_b(_s, stats); _s[2] += sub;
#if HS == 4
#define SUMS(i_) float64 x##i_; { int5 _s = {0, 1, y##i_ + q, b##i_ + kv, 0}; SUM(_a) SUM(_b) SUM(_c) SUM(_d) \
                x##i_ = v_f32_sel_geq_i32_b(LK, 2, v_f32_sel_eq_i32_b(LK, 3, _d, _c), v_f32_sel_eq_i32_b(LK, 1, _b, _a)); }
#else
#define SUMS(i_) float64 x##i_; { int5 _s = {0, 1, y##i_ + q, b##i_ + kv, 0}; SUM(_a) SUM(_b) x##i_ = v_f32_sel_eq_i32_b(LK, 1, _b, _a); }
#endif
#define JOIN(a_, b_, q_) a_ = v_f32_sel_geq_i32_b(LQ, q_, b_, a_);
                SUMS(0) SUMS(1) SUMS(2) SUMS(3)
                JOIN(x0, x1, 1) JOIN(x2, x3, 3) JOIN(x0, x2, 2)
#if SV == 8
                SUMS(4) SUMS(5) SUMS(6) SUMS(7)
                JOIN(x4, x5, 5) JOIN(x6, x7, 7) JOIN(x4, x6, 6) JOIN(x0, x4, 4)
#endif
                IV[v] = rcp_pos(x0, kexp);
                q += HS * sub; { const int _e = q == qe; q = _e ? 0 : q; kv += _e; }
            }
        }
        START
#define PLD(i_) { int5 _r = _p; _r[1] += sub * (i_ / VH); _r[0] += 128 * (i_ % VH); \
        p##i_.v1 = v_f32_ld_tnsr_b(_r, part); _r[0] += 64; p##i_.v2 = v_f32_ld_tnsr_b(_r, part); }
        // 1 / s of head i_ of the step: lane (_y % SV) HS + i_ of each 16 of its vector
#define PAT(i_) (unsigned char)(0x80 + ((((_at + i_) & 8) << 2) | ((_at + i_) & 7)))
#define FIRST { \
        int5 _c = {0, t, 0, 0, 0}, _p = {kv * voff, q + lt, sb * ATT_NKV + kv, 0, 0}; \
        const int _y = t - t0, _at = (_y & (SV - 1)) * HS; const float64 _iv = IV[_y / SV * un + u - u0]; \
        LOOKUPS PLD(0) PLD(1) PLD(2) PLD(3) \
        LOOKED \
        s0 = v_f32_shuffle_b(_iv, PAT(0 / VH), 0, _iv); s1 = v_f32_shuffle_b(_iv, PAT(1 / VH), 0, _iv); \
        s2 = v_f32_shuffle_b(_iv, PAT(2 / VH), 0, _iv); s3 = v_f32_shuffle_b(_iv, PAT(3 / VH), 0, _iv); \
        _c[0] = u * 512; c = _c; NEXT }
        float64 s0, s1, s2, s3;
        float128 p0, p1, p2, p3;
        FIRST
#pragma nounroll
        for (int j = 1; j < n; ++j) {
            ROW(0, s0) ROW(1, s1) ROW(2, s2) ROW(3, s3)
            const int5 c1 = c; int5 c2 = c; c2[0] += 256;
            FIRST
            ST(c1, 0, 1) ST(c2, 2, 3)
        }
        { ROW(0, s0) ROW(1, s1) ROW(2, s2) ROW(3, s3) int5 c2 = c; c2[0] += 256; ST(c, 0, 1) ST(c2, 2, 3) }
    }
}
