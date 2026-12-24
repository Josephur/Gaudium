// gaudium_moe_route: the MoE router's top-K selection and weights for T rows (issue #8). One index-space point = one row.
//
//  in0  logits bf16 {E, T}   the router GEMM output in the model dtype (E = 128 * NB experts, NB <= 4)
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
//   selection  the K largest logits, a tie goes to the lower expert id. Softmax is monotonic, so this is the top-K of p, decided on the
//              bf16 logits themselves (no exp rounding can reorder two experts).
//   weights    p_k = exp(l_k - l_max) in f32 for the K selected (k = 0 is the largest), S = p_0 + p_1 + ... + p_{K-1} summed in that
//              order, w_k = bf16(p_k * (1 / S)), round to nearest even. The softmax normaliser over all E cancels in the
//              renormalisation and is not computed. A weight can differ from the reference's by one bf16 ulp (different exp and
//              division rounding in f32); the selection cannot, except between exactly equal logits.
// The weights are computed HERE for every consumer: device experts, host (CPU) experts and the combine kernel all read this table,
// so where an expert runs never changes its weight.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_F(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MOVDG_I(a, s0, s1, s2, s3, inc) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
// max / min over all 64 lanes, broadcast to every lane (xor-butterfly shuffles inside each 16-lane dual group)
#define REDUCE_MAX_I(a, P8, P4, P2, P1) ({ int64 _a = (a); int64 _r; \
    _r = MOVDG_I(_a, 1, 2, 3, 0, _a); _a = v_i32_max_b(_a, _r); _r = MOVDG_I(_a, 2, 3, 0, 1, _a); _a = v_i32_max_b(_a, _r); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P8, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P2, 0, _a)); _a = v_i32_max_b(_a, v_i32_shuffle_b(_a, P1, 0, _a)); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define NEG_KEY ((int)0x80000000)
#define BIG 0x7fffffff
#define MAXV 8    // f32 vectors of one row's logits: E <= 512
#define MAXK 12

// Routed-only rows of 256 experts and K = 8, up to ROWS a pass: the same values as the loop in main, in another order of work.
//   - The tables of exp, reciprocal and sigmoid do not fit the table cache together, so every pass takes one function for all of its rows.
//   - Finding a maximum is a chain of dependent steps, so ROWS_TOGETHER rows go through it side by side.
#ifdef SG
#define ROWS 16
#define ROWS_TOGETHER 4
__local__ int64 WIN[ROWS];      // lane k: key of the k-th winner
__local__ float64 VAL[ROWS];    // lane k: exponent, then exp
__local__ float64 SUM[ROWS];
__local__ int64 WI[MAXK];
#define LANE(k) ((unsigned char)(((k) & 7) | (((k) >> 3) << 5) | 0x80))
#define BCAST_F(a, k) v_f32_shuffle_b((a), (uchar256)LANE(k), 0, (a))    // `a` holds one dual group four times
#define BCAST_I(a, k) v_i32_shuffle_b((a), (uchar256)LANE(k), 0, (a))

template <int R>
static inline void winners(tensor logits, int t, int r0, int64 lane, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    int64 pk[R][4], top[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        top[r] = 0;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int5 xc = {128 * b, t + r, 0, 0, 0};
            const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, logits));
            const int64 b0 = __builtin_astype(x.v1 + 0.0f, int64), b1 = __builtin_astype(x.v2 + 0.0f, int64), id = lane * 2 + 128 * b;
            pk[r][2 * b] = v_i32_sel_less_i32_b(b0, 0, b0 ^ 0x7FFF0000, b0) | (0xFFFF - id);
            pk[r][2 * b + 1] = v_i32_sel_less_i32_b(b1, 0, b1 ^ 0x7FFF0000, b1) | (0xFFFF - (id + 1));
        }
    }
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 8; ++k) {
        int64 a[R], o[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) a[r] = v_i32_max_b(v_i32_max_b(pk[r][0], pk[r][1]), v_i32_max_b(pk[r][2], pk[r][3]));
        #pragma unroll
        for (int r = 0; r < R; ++r) { o[r] = MOVDG_I(a[r], 1, 2, 3, 0, a[r]); a[r] = v_i32_max_b(a[r], o[r]); }
        #pragma unroll
        for (int r = 0; r < R; ++r) { o[r] = MOVDG_I(a[r], 2, 3, 0, 1, a[r]); a[r] = v_i32_max_b(a[r], o[r]); }
        #pragma unroll
        for (int r = 0; r < R; ++r) a[r] = v_i32_max_b(a[r], v_i32_shuffle_b(a[r], P8, 0, a[r]));
        #pragma unroll
        for (int r = 0; r < R; ++r) a[r] = v_i32_max_b(a[r], v_i32_shuffle_b(a[r], P4, 0, a[r]));
        #pragma unroll
        for (int r = 0; r < R; ++r) a[r] = v_i32_max_b(a[r], v_i32_shuffle_b(a[r], P2, 0, a[r]));
        #pragma unroll
        for (int r = 0; r < R; ++r) a[r] = v_i32_max_b(a[r], v_i32_shuffle_b(a[r], P1, 0, a[r]));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) pk[r][v] = v_i32_sel_eq_i32_b(pk[r][v], a[r], NEG_KEY, pk[r][v]);
            top[r] = v_i32_sel_eq_i32_b(lane, k, a[r], top[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) WIN[r0 + r] = MOVDG_I(top[r], 0, 0, 0, 0, top[r]);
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
    for (; r < rows; ++r) winners<1>(logits, first + r, r, lane, P8, P4, P2, P1);
    for (r = 0; r < rows; ++r) {
        const int64 hi = WIN[r] & (int)0xFFFF0000;
        const float64 m = __builtin_astype(v_i32_sel_less_i32_b(hi, 0, hi ^ 0x7FFF0000, hi), float64);
        const float64 p = v_exp_f32(m - BCAST_F(m, 0));
        float64 sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum = sum + BCAST_F(p, k);
        VAL[r] = p; SUM[r] = sum;
    }
    for (r = 0; r < rows; ++r) {
        float128 q; q.v1 = VAL[r] * v_reciprocal_f32(SUM[r]); q.v2 = q.v1;
        const float64 weight = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(q)).v1;
        const int64 id = 0xFFFF - (WIN[r] & 0xFFFF);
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
    const int NB = get_dim_size(logits, 0) / 128;       // bf16 vectors per row; each converts to two f32 vectors (even / odd channels)
#ifdef SG
    if (K == 8 && NB == 2 && (flags & 1) != 0) {
        const int end = idx[0] + isz[0];
        for (int t = idx[0]; t < end; t += ROWS) routed_rows(logits, sgl, ids, w, wd2, wb, t, s_i32_min(ROWS, end - t), lane, P8, P4, P2, P1);
        return;
    }
#endif
#ifdef SG    // the two ways never run in one call: together their arrays would not fit the 64 vectors of VLM
    __local__ int64 *PK = WIN, *ID = WIN + MAXV; __local__ float64 *WV = VAL;
#else
    int64 PK[MAXV]; int64 ID[MAXV]; float64 WV[MAXK]; int64 WI[MAXK];
#endif
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        for (int b = 0; b < NB; ++b) {
            int5 xc = {128 * b, t, 0, 0, 0};
            float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, logits));
            ID[2 * b] = lane * 2 + 128 * b; ID[2 * b + 1] = ID[2 * b] + 1;        // expert id of each lane
            // Pack (order-preserving bf16 upper 16 bits, 0xFFFF - expert_id) into signed i32 so one
            // REDUCE_MAX_I picks the largest logit and breaks exact ties to the lowest expert id.
            int64 b0 = __builtin_astype(x.v1 + 0.0f, int64);
            int64 b1 = __builtin_astype(x.v2 + 0.0f, int64);
            int64 o0 = v_i32_sel_less_i32_b(b0, 0, b0 ^ 0x7FFF0000, b0);
            int64 o1 = v_i32_sel_less_i32_b(b1, 0, b1 ^ 0x7FFF0000, b1);
            PK[2 * b]     = o0 | (0xFFFF - ID[2 * b]);
            PK[2 * b + 1] = o1 | (0xFFFF - ID[2 * b + 1]);
        }
        // the K largest, in descending order; ties to the lower id
        float64 M0 = 0.f, m_vec = 0.f;
        for (int k = 0; k < K; ++k) {
            int64 mx = PK[0];
            for (int v = 1; v < 2 * NB; ++v) mx = v_i32_max_b(mx, PK[v]);
            const int64 win = REDUCE_MAX_I(mx, P8, P4, P2, P1);
            for (int v = 0; v < 2 * NB; ++v) PK[v] = v_i32_sel_eq_i32_b(PK[v], win, NEG_KEY, PK[v]);
            const int64 wi = 0xFFFF - (win & 0xFFFF);
            const int64 hi = win & (int)0xFFFF0000;
            const int64 raw = v_i32_sel_less_i32_b(hi, 0, hi ^ 0x7FFF0000, hi);
            const float64 m = __builtin_astype(raw, float64);
            if (k == 0) M0 = m;
            m_vec = v_f32_sel_eq_i32_b(lane, k, m, m_vec);
            WI[k] = wi;
        }
        // One vectorized exp + bf16 round for all K winners (summed in descending order 0..K-1).
        const float64 p_vec = v_exp_f32(m_vec - M0);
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
                for (int k = 0; k < K; ++k) { d.v1 = v_f32_sel_eq_i32_b(ID[2 * b], WI[k], WV[k], d.v1); d.v2 = v_f32_sel_eq_i32_b(ID[2 * b + 1], WI[k], WV[k], d.v2); }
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
        for (int j = 0; j < K; ++j) {
            int64 cur = WI[0];
            for (int k = 1; k < K; ++k) cur = v_i32_min_b(cur, WI[k]);
            float64 ws = 0.f;
            for (int k = 0; k < K; ++k) ws = v_f32_sel_eq_i32_b(WI[k], cur, WV[k], ws);
            for (int k = 0; k < K; ++k) WI[k] = v_i32_sel_eq_i32_b(WI[k], cur, BIG, WI[k]);
            id_out = v_i32_sel_eq_i32_b(lane, j, cur, id_out);
            w_out = v_f32_sel_eq_i32_b(lane, j, ws, w_out);
        }
        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr(oc, ids, id_out);
        v_f32_st_tnsr(oc, w, w_out);
        { float128 wp; wp.v1 = w_out; wp.v2 = w_out; v_bf16_st_tnsr(oc, wb, v_convert_f32_to_bf16_all_b(wp, SW_LINEAR | SW_RHNE)); }
    }
}
