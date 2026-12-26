// Several rows of a masked softmax side by side, over pieces of 128 keys: their loads, reductions and exp chains overlap, so no row
// waits alone for its scores or for its two reductions. Shared by gaudium_attn_softmax_pack (attn_softmax_chunk_gaudi2.c -DPACKED)
// and gaudium_ga_softmax_ring. A key a row does not read gives nothing to its maximum and 0 to its sum, so the row's bits do not
// depend on the rows beside it; pieces that none of them reads are left out and only get their zeros (ROWS_ZERO).
// Before the macros are used, the kernel defines for its row k (0, 1, ..) and a vector of 64 keys from key jj on
//   ROWS_AT(jj, k)     the coordinates of the vector in the scores and in P
//   ROWS_OK(jj, k)     the lanes whose key the row reads (bool64)
//   ROWS_XV(k, v)      where the scores of vector v of the piece j are kept between the two sweeps (local memory)
//   ROWS_EXP_OF(x)     its exp of x <= 0
// and has m<k>, j, scores, P, low (-87.0f), zero (0.f), none16 (bfloat128 zeros) in scope.
#ifndef SOFTMAX_ROWS_H
#define SOFTMAX_ROWS_H
// one vector of sweep 1: the scores to local memory, those the row reads to its maximum
#define ROWS_MAX(k, v) { int5 _c = ROWS_AT(j + 64 * (v), k); const float64 _x = v_f32_ld_tnsr_b(_c, scores); \
    ROWS_XV(k, v) = _x; m##k = v_f32_max_vb(m##k, _x, 0, m##k, ROWS_OK(j + 64 * (v), k), 0); }
// one vector of sweep 2: exp of the scores the row reads, else 0
#define ROWS_EXP(k, v) ({ const bool64 _ok = ROWS_OK(j + 64 * (v), k); \
    v_f32_mov_vb(ROWS_EXP_OF(v_f32_sub_vb(ROWS_XV(k, v), m##k, 0, low, _ok, 0)), 0, zero, _ok, 0); })
// the weights of the piece, or its zeros
#define ROWS_PUT(k, a_, b_) { float128 _f; _f.v1 = a_; _f.v2 = b_; int5 _o = ROWS_AT(j, k); v_bf16_st_tnsr(_o, P, v_convert_f32_to_bf16_all_b(_f)); }
#define ROWS_ZERO(k) { int5 _o = ROWS_AT(j, k); v_bf16_st_tnsr(_o, P, none16); }
#endif
