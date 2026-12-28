// gaudium_moe_route: the MoE router's top-K selection and weights for T rows (issue #8). One index-space point = one row.
//
//  in0  logits f32 {E, T}    the router GEMM's 32-bit sums, not rounded (E = 128 * NB experts, NB <= 4). Rounded to BF16, many scores near the
//                            K-th place are equal and other experts win than in the 32-bit model, which costs more than all other roundings
//  out0 ids    i32  {K, T}   the K selected experts of each row in ASCENDING expert id (the reference accumulates the expert
//                            outputs of a row in that order)
//  out1 w      f32  {K, T}   their weights (values exactly representable in bf16), aligned with ids
//  out2 wd     bf16 {E, T}   the same weights as a dense table: wd[e, t] = weight of expert e for row t, 0 when not selected
//  out3 wd2    f32  {E/2 + 64, 2, T}   the dense table in scalar-addressable form for gaudium_moe_act: w(e, t) = wd2[e >> 1, e & 1, t].
//                            Slot [E/2, 0, t] is the weight of the SHARED expert's block: sigmoid(sgl[t]) when sgl is given, else 0.
//  out4 wb     bf16 {K, T}   the weights of out1 as bf16 (the SDK `moe` node's router_weights input)
//  in1  sgl    bf16 {1, T}   optional (the SG build): the shared-expert gate logit w_sg . h
//  scalar: K (1 .. 12)
//
// Semantics. The reference (HF Qwen3_5MoeTopKRouter / Qwen4Exp router) is: p = softmax_f32(logits) over all E, top-K of p, renormalise
// by the sum of the K, cast to the model dtype. Here:
//   selection  the K largest logits, compared in all 32 bits; a tie (zeros of both signs tie) goes to the lower expert id. Softmax is
//              monotonic, so this is the top-K of p without the roundings of exp. The choice is a function of the row alone: no other row
//              of the call takes part in it. A NaN of either sign is above every number: its row gets the weights NaN, never a usable
//              route that leaves the NaN out.
//   weights    p_k = exp(l_k - l_max) in f32 for the K selected (k = 0 is the largest), S = p_0 + p_1 + ... + p_{K-1} summed in that
//              order, w_k = bf16(p_k * (1 / S)), round to nearest even. The softmax normaliser over all E cancels in the
//              renormalisation and is not computed. A weight can differ from the reference's by one bf16 ulp (different exp and
//              division rounding in f32); the selection cannot, except between logits so close that exp gives equal p.
// The weights are computed HERE for every consumer: device experts, host (CPU) experts and the combine kernel all read this table,
// so where an expert runs never changes its weight.
#include "exp_decay.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_F(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
// max / min over all 64 lanes, broadcast to every lane (xor-butterfly shuffles inside each 16-lane dual group)
#define REDUCE_I(op, a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = op(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = op(_a, _r); \
    _a = op(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = op(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = op(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = op(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE_MAX_I(a, P8, P4, P2, P1) REDUCE_I(v_i32_max_b, a, P8, P4, P2, P1)
#define REDUCE_MIN_I(a, P8, P4, P2, P1) REDUCE_I(v_i32_min_b, a, P8, P4, P2, P1)
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define NEG_KEY ((int)0x80000000)     // below the key of every number: a lane that has won already
// An int whose order is the order of the values: the bits of a number, turned round below zero. All 32 bits count.
#define KEY(x) ({ const int64 _b = __builtin_astype((x) + 0.0f, int64); const int64 _o = v_i32_sel_less_i32_b(_b, 0, _b ^ 0x7FFFFFFF, _b); \
    v_i32_sel_grt_i32_b(_b & 0x7FFFFFFF, 0x7F800000, 0x7FFFFFFF, _o); })
#define VALUE(k) ({ const int64 _k = (k); __builtin_astype(v_i32_sel_less_i32_b(_k, 0, _k ^ 0x7FFFFFFF, _k), float64); })
// exp of a score less the best one: nothing below -87, and a NaN stays one
#define SHARE(x) ({ const float64 _x = (x); v_f32_sel_neq_f32_b(_x, _x, _x, v_f32_sel_less_f32_b(_x, -87.0f, 0.0f, DEXP(_x))); })
#define BIG 0x7fffffff
#define MAXV 8    // f32 vectors of one row's logits: E <= 512
#define MAXK 12

// Routed-only rows of 256 experts and K = 8, up to ROWS a pass: the same values as the loop in main, in another order of work.
//   - Every pass takes one function for all of its rows: tables that do not fit the table cache together would push each other out.
//   - Finding a maximum is a chain of dependent steps, so ROWS_TOGETHER rows go through it side by side.
#ifdef SG
#define ROWS 12       // three times four: the arrays below and what the compiler puts beside them stay inside 64 vectors
#define ROWS_TOGETHER 4
__local__ int64 WIN[ROWS];      // lane k: expert of the k-th winner
__local__ float64 VAL[ROWS];    // lane k: its logit, then exp
__local__ float64 SUM[ROWS];
__local__ int64 WI[MAXK];
#define LANE(k) ((unsigned char)(((k) & 7) | (((k) >> 3) << 5) | 0x80))
#define BCAST_F(a, k) v_f32_shuffle_b((a), (uchar256)LANE(k), 0, (a))    // `a` holds one dual group four times
#define BCAST_I(a, k) v_i32_shuffle_b((a), (uchar256)LANE(k), 0, (a))

template <int R>
static inline void winners(tensor logits, int t, int r0, int64 lane, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    int64 pk[R][4], top[R], who[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        top[r] = 0; who[r] = 0;
        #pragma unroll
        for (int v = 0; v < 4; ++v) pk[r][v] = KEY(v_f32_ld_tnsr_b(((int5){64 * v, t + r, 0, 0, 0}), logits));
    }
#define EACH for (int r = 0; r < R; ++r)
#define FOLD(op, a, o) \
    _Pragma("unroll") EACH { o[r] = MOVDG_I(a[r], 1, 2, 3, 0, a[r]); a[r] = op(a[r], o[r]); } \
    _Pragma("unroll") EACH { o[r] = MOVDG_I(a[r], 2, 3, 0, 1, a[r]); a[r] = op(a[r], o[r]); } \
    _Pragma("unroll") EACH a[r] = op(a[r], v_i32_shuffle_b(a[r], P8, 0, a[r])); \
    _Pragma("unroll") EACH a[r] = op(a[r], v_i32_shuffle_b(a[r], P4, 0, a[r])); \
    _Pragma("unroll") EACH a[r] = op(a[r], v_i32_shuffle_b(a[r], P2, 0, a[r])); \
    _Pragma("unroll") EACH a[r] = op(a[r], v_i32_shuffle_b(a[r], P1, 0, a[r]));
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 8; ++k) {
        int64 a[R], o[R], id[R];
        #pragma unroll
        EACH a[r] = v_i32_max_b(v_i32_max_b(pk[r][0], pk[r][1]), v_i32_max_b(pk[r][2], pk[r][3]));
        FOLD(v_i32_max_b, a, o)
        #pragma unroll
        EACH {      // the lowest expert that has this key
            id[r] = v_i32_sel_eq_i32_b(pk[r][0], a[r], lane, BIG);
            #pragma unroll
            for (int v = 1; v < 4; ++v) id[r] = v_i32_min_b(id[r], v_i32_sel_eq_i32_b(pk[r][v], a[r], lane + 64 * v, BIG));
        }
        FOLD(v_i32_min_b, id, o)
        #pragma unroll
        EACH {
            #pragma unroll
            for (int v = 0; v < 4; ++v) pk[r][v] = v_i32_sel_eq_i32_b(lane + 64 * v, id[r], NEG_KEY, pk[r][v]);
            top[r] = v_i32_sel_eq_i32_b(lane, k, a[r], top[r]);
            who[r] = v_i32_sel_eq_i32_b(lane, k, id[r], who[r]);
        }
    }
    #pragma unroll
    EACH { VAL[r0 + r] = VALUE(MOVDG_I(top[r], 0, 0, 0, 0, top[r])); WIN[r0 + r] = MOVDG_I(who[r], 0, 0, 0, 0, who[r]); }
#undef FOLD
#undef EACH
}

static inline void routed_rows(tensor logits, tensor sgl, tensor ids, tensor w, tensor wd2, tensor wb, int first, int rows, int64 lane,
                               uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    for (int r = 0; r < rows; ++r) {
        int5 sc = {0, first + r, 0, 0, 0}, o2 = {128, 0, first + r, 0, 0};
        const float128 sx = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sgl));
        v_f32_st_tnsr(o2, wd2, v_sigmoid_f32(sx.v1)); o2[1] = 1; const float64 z0 = 0.f; v_f32_st_tnsr(o2, wd2, z0);
    }
    int r = 0;
    for (; r + ROWS_TOGETHER <= rows; r += ROWS_TOGETHER) winners<ROWS_TOGETHER>(logits, first + r, r, lane, P8, P4, P2, P1);
    if (rows - r == 3) winners<3>(logits, first + r, r, lane, P8, P4, P2, P1);
    if (rows - r == 2) winners<2>(logits, first + r, r, lane, P8, P4, P2, P1);
    if (rows - r == 1) winners<1>(logits, first + r, r, lane, P8, P4, P2, P1);
    for (r = 0; r < rows; ++r) {
        const float64 m = VAL[r];
        const float64 p = SHARE(m - BCAST_F(m, 0));
        float64 sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum = sum + BCAST_F(p, k);
        VAL[r] = p; SUM[r] = sum;
    }
    for (r = 0; r < rows; ++r) {
        float128 q; q.v1 = VAL[r] * v_reciprocal_f32(SUM[r]); q.v2 = q.v1;
        const float64 weight = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q)).v1;
        const int64 id = WIN[r];
        // lane k: how many winners have a lower id than winner k, its place in the output
        int64 place = 0, id_out = 0;
        float64 w_out = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) place = place + v_i32_sel_grt_i32_b(id, BCAST_I(id, k), 1, 0);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int64 at = BCAST_I(place, k);
            id_out = v_i32_sel_eq_i32_b(lane, at, BCAST_I(id, k), id_out);
            w_out = v_f32_sel_eq_i32_b(lane, at, BCAST_F(weight, k), w_out);
        }
        int5 oc = {0, first + r, 0, 0, 0};
        v_i32_st_tnsr(oc, ids, id_out);
        v_f32_st_tnsr(oc, w, w_out);
        float128 wp; wp.v1 = w_out; wp.v2 = w_out;
        v_bf16_st_tnsr(oc, wb, v_convert_f32_to_bf16_all_b(wp, SW_LINEAR | SW_RHNE));
    }
}
#endif

#ifdef SG
void main(tensor logits, tensor sgl, tensor ids, tensor w, tensor wd, tensor wd2, tensor wb, int K, int flags)
#else
void main(tensor logits, tensor ids, tensor w, tensor wd, tensor wd2, tensor wb, int K, int flags)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int NB = get_dim_size(logits, 0) / 128;       // 128 experts: two vectors of logits, one of the dense table
#ifdef SG
    if (K == 8 && NB == 2 && (flags & 1) != 0) {
        const int end = idx[0] + isz[0];
        for (int t = idx[0]; t < end; t += ROWS) routed_rows(logits, sgl, ids, w, wd2, wb, t, s_i32_min(ROWS, end - t), lane, P8, P4, P2, P1);
        return;
    }
#endif
#ifdef SG    // the two ways never run in one call: together their arrays would not fit the 64 vectors of VLM
    __local__ int64 *PK = WIN; __local__ float64 *WV = VAL;
#else
    int64 PK[MAXV]; float64 WV[MAXK]; int64 WI[MAXK];
#endif
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
#ifndef SG
#pragma unroll 2
#endif
        for (int v = 0; v < 2 * NB; ++v) PK[v] = KEY(v_f32_ld_tnsr_b(((int5){64 * v, t, 0, 0, 0}), logits));
        // the K largest, in descending order; ties to the lower id
        float64 M0 = 0.f, m_vec = 0.f;
#ifndef SG
        int64 winners_by_score = 0;
#endif
        for (int k = 0; k < K; ++k) {
            int64 mx = PK[0];
            for (int v = 1; v < 2 * NB; ++v) mx = v_i32_max_b(mx, PK[v]);
            const int64 win = REDUCE_MAX_I(mx, P8, P4, P2, P1);
            int64 at = BIG;         // the lowest expert that has this key
#ifndef SG
#pragma unroll 2
#endif
            for (int v = 0; v < 2 * NB; ++v) at = v_i32_min_b(at, v_i32_sel_eq_i32_b(PK[v], win, lane + 64 * v, BIG));
            const int64 wi = REDUCE_MIN_I(at, P8, P4, P2, P1);
#ifndef SG
#pragma unroll 2
#endif
            for (int v = 0; v < 2 * NB; ++v) PK[v] = v_i32_sel_eq_i32_b(lane + 64 * v, wi, NEG_KEY, PK[v]);
            const float64 m = VALUE(win);
            if (k == 0) M0 = m;
            m_vec = v_f32_sel_eq_i32_b(lane, k, m, m_vec);
            WI[k] = wi;
#ifndef SG
            winners_by_score = v_i32_sel_eq_i32_b(lane, k, wi, winners_by_score);
#endif
        }
        // One vectorized exp + bf16 round for all K winners (summed in descending order 0..K-1).
        const float64 p_vec = SHARE(m_vec - M0);
        const float64 p_dg0 = MOVDG_F(p_vec, 0, 0, 0, 0, p_vec);
        float64 S = 0.f;
        for (int k = 0; k < K; ++k) {
            const uchar256 pk = (unsigned char)(((k & 7) | ((k >> 3) << 5)) | 0x80);
            S = S + v_f32_shuffle_b(p_dg0, pk, 0, p_dg0);
        }
        const float64 invS = v_reciprocal_f32(S);
        float128 wpr; wpr.v1 = p_vec * invS; wpr.v2 = wpr.v1;
        const float64 w_vec = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(wpr)).v1;
        const float64 w_dg0 = MOVDG_F(w_vec, 0, 0, 0, 0, w_vec);
        for (int k = 0; k < K; ++k) {
            const uchar256 pk = (unsigned char)(((k & 7) | ((k >> 3) << 5)) | 0x80);
            WV[k] = v_f32_shuffle_b(w_dg0, pk, 0, w_dg0);
        }
        // dense table (skipped when flags & 1 for routed-only callers that read only ids/w/wb and shared slot E/2)
        if ((flags & 1) == 0) {
            for (int b = 0; b < NB; ++b) {
                float128 d; d.v1 = 0.f; d.v2 = 0.f;
                const int64 even = lane * 2 + 128 * b;             // experts of the lanes of d.v1, d.v2 has the ones behind them
                for (int k = 0; k < K; ++k) { d.v1 = v_f32_sel_eq_i32_b(even, WI[k], WV[k], d.v1); d.v2 = v_f32_sel_eq_i32_b(even + 1, WI[k], WV[k], d.v2); }
                int5 oc = {128 * b, t, 0, 0, 0};
                v_bf16_st_tnsr(oc, wd, v_convert_f32_to_bf16_all_b(d));
                int5 o2 = {64 * b, 0, t, 0, 0};                    // lane j of d.v1 is expert 128 b + 2 j: slot [64 b + j, 0]; d.v2: the odd experts, [.., 1]
                v_f32_st_tnsr(o2, wd2, d.v1); o2[1] = 1; v_f32_st_tnsr(o2, wd2, d.v2);
            }
        }
        {   // the shared expert's block weight in slot [E/2, 0] (the 64 slots from E/2 are padding, so the vector store stays in bounds)
            int5 o2 = {64 * NB, 0, t, 0, 0}; float64 sg = 0.f;
#ifdef SG
            int5 sc = {0, t, 0, 0, 0};
            float128 sx = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sgl));   // lane 0 of v1 = sgl[0, t]; the other lanes are padding
            sg = v_sigmoid_f32(sx.v1);
#endif
            v_f32_st_tnsr(o2, wd2, sg); o2[1] = 1; const float64 z0 = 0.f; v_f32_st_tnsr(o2, wd2, z0);
        }
        // the K (id, weight) pairs in ascending id, packed into one vector store per output tensor
        int64 id_out = 0;
        float64 w_out = 0.f;
#ifdef SG
        for (int j = 0; j < K; ++j) {
            int64 cur = WI[0];
            for (int k = 1; k < K; ++k) cur = v_i32_min_b(cur, WI[k]);
            float64 ws = 0.f;
            for (int k = 0; k < K; ++k) ws = v_f32_sel_eq_i32_b(WI[k], cur, WV[k], ws);
            for (int k = 0; k < K; ++k) WI[k] = v_i32_sel_eq_i32_b(WI[k], cur, BIG, WI[k]);
            id_out = v_i32_sel_eq_i32_b(lane, j, cur, id_out);
            w_out = v_f32_sel_eq_i32_b(lane, j, ws, w_out);
        }
#else
        // The K IDs are distinct. Count smaller IDs in parallel to get each
        // winner's output lane, keeping weights in score order until this scatter.
        int64 rank = 0;
        for (int k = 0; k < K; ++k)
            rank += v_i32_sel_less_i32_b(WI[k], winners_by_score, 1, 0);
        const int64 ranks = MOVDG_I(rank, 0, 0, 0, 0, rank);
        for (int k = 0; k < K; ++k) {
            const uchar256 pk = (unsigned char)(((k & 7) | ((k >> 3) << 5)) | 0x80);
            const int64 j = v_i32_shuffle_b(ranks, pk, 0, ranks);
            id_out = v_i32_sel_eq_i32_b(lane, j, WI[k], id_out);
            w_out = v_f32_sel_eq_i32_b(lane, j, WV[k], w_out);
        }
#endif
        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr(oc, ids, id_out);
        v_f32_st_tnsr(oc, w, w_out);
        { float128 wp; wp.v1 = w_out; wp.v2 = w_out; v_bf16_st_tnsr(oc, wb, v_convert_f32_to_bf16_all_b(wp, SW_LINEAR | SW_RHNE)); }
    }
}
