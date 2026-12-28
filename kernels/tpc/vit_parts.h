// What the vision encoder kernels (engine/direct_vit) read from a matrix product and hand to the next one. A product's result comes as
// f32 rows in channel order. A product's bf16 rows carry a value as two parts, hi = bf16(v) and lo = bf16(v - hi), about 16 bits of it:
// N rows of hi, then N rows of lo, and the two results add up to the product of v.
#pragma once
#include "wh256.h"
#define PAIR_PATTERNS \
    const uchar256 _pl = (read_lane_id_1b_b() >> 2) & 15, _pl8 = _pl & 7; \
    const uchar256 PAIR_G = wh_shuf_enc((_pl & 8) | ((_pl8 & 3) << 1) | (_pl8 >> 2)), PAIR_4 = wh_xor_pat(_pl, 4), PAIR_8 = wh_xor_pat(_pl, 8); \
    const int64 _pn = (int64)read_lane_id_4b_b(), PAIR_ODD = v_i32_and_b(v_i32_xor_b(v_i32_shr_b(_pn, 2), v_i32_shr_b(_pn, 3)), 1);
// 128 f32 channels of t from c on, in the lane order of a pair of vectors that converts to one bf16 vector
#define LD_PAIR(c_, t_) ({ int5 _pc = (c_); const float64 _p0 = v_f32_ld_tnsr_b(_pc, t_); _pc[0] += 64; const float64 _p1 = v_f32_ld_tnsr_b(_pc, t_); \
    float128 _pw; WH_DEINTERLEAVE_PAIR(_p0, _p1, _pw.v1, _pw.v2, PAIR_G, PAIR_4, PAIR_8, PAIR_ODD); _pw; })
// the lo part of the pair r_ behind its hi part
#define LO_PART(r_, hi_) ({ const float128 _ph = v_convert_bf16_to_f32_all_b(hi_); float128 _pr = (r_); _pr.v1 = _pr.v1 - _ph.v1; _pr.v2 = _pr.v2 - _ph.v2; \
    v_convert_f32_to_bf16_all_b(_pr); })
// the sum of row c_ and the one rest_ rows behind it: what a product made of the two parts of a row (rest_ > 0)
#define LD_SUM(c_, t_, rest_) ({ int5 _lc = (c_); float128 _ls = LD_PAIR(_lc, t_); \
    if ((rest_) > 0) { _lc[1] += (rest_); const float128 _ll = LD_PAIR(_lc, t_); _ls.v1 = _ls.v1 + _ll.v1; _ls.v2 = _ls.v2 + _ll.v2; } _ls; })
// the pair r_ at c_, and its lo part rest_ rows behind it (rest_ > 0)
#define ST_PARTS(c_, o_, rest_, r_) { int5 _sc = (c_); const float128 _sr = (r_); const bfloat128 _sh = v_convert_f32_to_bf16_all_b(_sr); \
    v_bf16_st_tnsr(_sc, o_, _sh); if ((rest_) > 0) { _sc[1] += (rest_); v_bf16_st_tnsr(_sc, o_, LO_PART(_sr, _sh)); } }
// Sum projection parts before one permutation. With a shared bias row,
// suppress the second load and the addition (including for negative zero).
#define LD_RESIDUAL(k_, n_, y_, rows_) ({ \
    const int5 _lo = {k_, (rows_) ? (n_) : 0, 0, 0, 0}, _hi = {(k_) + 64, (rows_) ? (n_) : 0, 0, 0, 0}; \
    const int5 _rest = {0, rows_, 0, 0, 0}; \
    const bool _pair = (rows_) > 0; \
    const float64 _a = v_f32_ld_tnsr_b(_lo, y_), _b = v_f32_ld_tnsr_b(_hi, y_); \
    const float64 _first = v_f32_add_b(_a, v_f32_ld_tnsr_b(_lo + _rest, y_, 0, 0, _pair), 0, _a, _pair); \
    const float64 _second = v_f32_add_b(_b, v_f32_ld_tnsr_b(_hi + _rest, y_, 0, 0, _pair), 0, _b, _pair); \
    float128 _r; \
    WH_DEINTERLEAVE_PAIR(_first, _second, _r.v1, _r.v2, PAIR_G, PAIR_4, PAIR_8, PAIR_ODD); _r; })
// Gated activations stay in channel order through the high and low casts.
#define ST_LINEAR_PARTS(c_, o_, rest_, r_) { \
    float128 _r = (r_); \
    const bfloat128 _hi = convert_float128_to_bfloat128(_r, SW_LINEAR | SW_RHNE); \
    const float128 _rounded = convert_bfloat128_to_float128(_hi, SW_LINEAR); \
    _r.v1 -= _rounded.v1; _r.v2 -= _rounded.v2; \
    v_bf16_st_tnsr(c_, o_, _hi); \
    v_bf16_st_tnsr((c_) + (rest_), o_, convert_float128_to_bfloat128(_r, SW_LINEAR | SW_RHNE)); }
// What a head's product of queries and keys takes, 3 x 128 lanes a row: [hi, lo, hi] of the queries on [hi, hi, lo] of the keys, so that it
// adds up hi hi + lo hi + hi lo. The values stay one part, and row r of every 128 rows of them is written at the lane its key has in the
// weights of vit_softmax (2 r below 64, 2 (r - 64) + 1 above).
#define QUERIES 0
#define KEYS 1
#define VALUES 2
#define ST_HEAD(n_, h_, o_, part_, r_) { const float128 _sr = (r_); const bfloat128 _sh = v_convert_f32_to_bf16_all_b(_sr); \
    if ((part_) == VALUES) { \
        const int _l = (n_) & 127; \
        v_bf16_st_tnsr(((int5){0, ((n_) - _l) + (_l < 64 ? 2 * _l : 2 * _l - 127), h_, 0, 0}), o_, _sh); \
    } else { \
        const bfloat128 _sl = LO_PART(_sr, _sh); \
        const int _at = (part_) == KEYS ? 256 : 128; \
        v_bf16_st_tnsr(((int5){0, n_, h_, 0, 0}), o_, _sh); \
        v_bf16_st_tnsr(((int5){384 - _at, n_, h_, 0, 0}), o_, _sh); \
        v_bf16_st_tnsr(((int5){_at, n_, h_, 0, 0}), o_, _sl); \
    } }
