// gdp_grid_gaudi2.c: exact chunk-16 (48 Householder sub-steps) Gated DeltaProduct recurrence on TPC.
//
// Arithmetic definition (bit-identical to gdp_chunks_gaudi2.c + MME DenseF32Batch::strict()):
//   Chunk size = 16 tokens = 48 sub-steps (u = 3*t + m, t in 0..15, m in 0..2). DK = 128, DV = 64, HK = HV = H.
//   E_tok[-1] = e_first() (lane 63 = 1, lanes 0..62 = 0).
//   For token t = 0..15:
//     x = E_tok[t-1] * eg[t]               (lane 63 holds G[t] = prod_{i=0..t} eg[i])
//     E_tok[t] = sel(3*t <= lane <= 3*t+2, 1.0f, x)
//     For m = 0..2 (u = 3*t + m):
//       A[u] = chain_{c=0..127} k[u][c] * S0[c]           (64-lane vector)
//       C[u][j] = chain_{c=0..127} k[u][c] * k[j][c]      (for j < u)
//       X[u] = chain_{j=0..u-1} ~(E_tok[t][j] * C[u][j]) * d[j]
//       d[u] = ~((v[u] - fma(G[t], A[u], X[u])) * beta[t, m])
//     B[t] = chain_{c=0..127} q[t][c] * S0[c]
//     R[t][j] = chain_{c=0..127} q[t][c] * k[j][c]        (for j <= 3*t + 2)
//     Y[t] = chain_{j=0..3*t+2} ~(E_tok[t][j] * R[t][j]) * d[j]
//     o[t] = fma(G[t], B[t], Y[t]) + 0.0f
//   After token t = 15 (u = 47):
//     Z[c] = chain_{u=0..47} ~(E_tok[15][u] * k[u][c]) * d[u]
//     S0'[c] = ~fma(G[15], S0[c], Z[c])
//
// How a token is computed: one walk over the 128 columns c. A turn of the walk takes k[0..47][c] (a KP column, lanes = sub-steps),
// puts the token's own k[.][c] into its three lanes, and adds the term c to eight chains at once, in four double-width
// multiply-adds: A[3t..3t+2] and B[t] with S0[c], C[3t..3t+2] and R[t] with the column. The four factors of a turn (k[3t+m][c],
// q[t][c] in every lane) are shared by both. Every chain still takes its terms one at a time in ascending c.
//
// Zero read-back invariant (tpc-no-read-back-in-one-launch.md):
//   - A KP column (0..127) is loaded before it is stored, and only in the walk of a chunk's first token of this launch; later
//     tokens of the launch take the columns from local memory (COLS).
//   - KP rows (128..223) are stored only. P (0..63) loads only indices < 3*t0 (earlier launches) and stores only >= 3*t0.
//     KP holds every key twice, by column and by row, and every writer of KP writes both: the columns are the copy this
//     kernel computes from, the rows are kept for the kernels that read the keys by row.
//   - When a step crosses a 16-token boundary, next_state writes S[into] (never S[par] when SLOTS==2) and
//     computes A/B for all post-boundary tokens directly from registers holding S[into] — never reloading S[into].
//
// Operands (supports 1 lane or L batched lanes, runtime H, SLOTS = 1 or 2):
//   0 q      f32 {128, H, T, L}
//   1 k      f32 {128, 3, H, T, L}
//   2 v      f32 {64, 3, H, T, L}
//   3 eg     f32 {64, T, L}
//   4 beta   f32 {64, 3, T, L}
//   5 cursor i32 {L}                 (starting token position of each lane)
//   6 valid  i32 {L}                 (valid rows in 1..T of each lane, or 0 meaning all T valid)
//   7 S      f32 {64, 128, H, SLOTS, L}   (in-place; SLOTS = 2 for exact draft rollback, 1 for K=0)
//   8 KP     f32 {64, 224, H, SLOTS, L}   (in-place; 0..127 k by col, 128..223 k by row: 2*u + hf)
//   9 P      f32 {64, 64,  H, SLOTS, L}   (in-place; 0..47 d[u], 48..63 E_tok[t])
//  10 o      f32 {64, H, T, L}
// Scalar: T (1 <= T <= 16). Index space: {H, L}.

#include "gdn_grid.h"

#define GDP_TOK 16
#define GDP_SUB 48

// VLM layout (no SFU LUT -> 80 KiB = 320 float64 vectors available; we use 258 vectors = 64.5 KiB):
//   COLS[128]: k[0..47][c] by column, between the tokens of a launch and for next_state
//   DN[48]:    d[u] of the chunk: this launch's sub-steps, and for next_state the earlier ones too
//   AB[64]:    0..47 = A[0..47], 48..63 = B[0..15] of the tokens after a chunk boundary
//   PATS[18]:  pat_of(0..15), and pat_of(0), pat_of(1) again (a turn loads the pattern two elements ahead)
__local__ float64 COLS[128];
__local__ float64 DN[48];
__local__ float64 AB[64];
__local__ float64 PATS[18];

#define LOCAL(arr_, i_) ((unsigned)&arr_[0] + 256u * (unsigned)(i_))
#define PAT_AT(addr_) v_u8_ld_l_v_b(addr_)
#define G0_OF(to, x) { const float64 y_ = (x); to = DG(y_, 0); (x) = v_f32_mov_dual_group_all_b(y_, 0xFFFFFFFF, 1, 2, 3, 0, WRA, y_); }
#define BY_GROUP(group, M) { const int g_ = (group); if (g_ < 2) { if (g_ == 0) { M(0) } else { M(1) } } else { if (g_ == 2) { M(2) } else { M(3) } } }

static inline float128 zero_pair() { float128 r; r.v1 = 0.f; r.v2 = 0.f; return r; }

// A turn of a token's walk, for the column c. It adds the terms of c, whose factors (E01, E23), state row (SV) and column (COL)
// the turn before has prepared, and prepares the same for c + 1. cs is c, cl is c + 1, la the place of c in COLS.
// There are two sets (a, b) of what a turn prepares: a turn reads one and fills the other, so no register is copied.
#define COL_SUMS(S_) { \
    a01 = MAC2(E01##S_, SV##S_, SV##S_, a01); a2b = MAC2(E23##S_, SV##S_, SV##S_, a2b); \
    c01 = MAC2(E01##S_, COL##S_, COL##S_, c01); c2r = MAC2(E23##S_, COL##S_, COL##S_, c2r); }
#define COL_KEEP(S_) { v_f32_st_tnsr(cs, KP, COL##S_, 0, to_kp, 0); v_f32_st_l_v(la, COL##S_, 0, to_loc, 0); }
#define SUB_FACTORS(S_, N_) { \
    E01##N_.v1 = ELEM(G0, PT##S_); E01##N_.v2 = ELEM(G1, PT##S_); E23##N_.v1 = ELEM(G2, PT##S_); E23##N_.v2 = ELEM(G3, PT##S_); }
#define COL_TURN(S_, N_) { \
    PT##N_ = PAT_AT(pa); \
    COL##N_ = v_f32_ld_l_v_b(la + 256); \
    COL##N_ = v_f32_ld_tnsr_b(cl, KP, 0, COL##N_, from_kp, 0); \
    SV##N_ = v_f32_ld_tnsr_b(cl, S, 0, zero, with_s, 0); \
    COL_KEEP(S_) \
    SUB_FACTORS(S_, N_) \
    COL_SUMS(S_) \
    COL##N_ = v_f32_mov_vb(E01##N_.v1, 0, COL##N_, m0, 0); \
    COL##N_ = v_f32_mov_vb(E01##N_.v2, 0, COL##N_, m1, 0); \
    COL##N_ = v_f32_mov_vb(E23##N_.v1, 0, COL##N_, m2, 0); \
    cs[1] += 1; cl[1] += 1; la += 256; pa += 256; }
#define COL_PAIRS { pa = LOCAL(PATS, 2); _Pragma("nounroll") for (int e_ = 0; e_ < 7; ++e_) { COL_TURN(a, b) COL_TURN(b, a) } COL_TURN(a, b) }
// Sixteen columns of one dual group; the last turn prepares the first column of the group NEXT.
#define COL_GROUP(NEXT) { \
    const float64 h0_ = DG(x0, NEXT), h1_ = DG(x1, NEXT), h2_ = DG(x2, NEXT), h3_ = DG(x3, NEXT); \
    COL_PAIRS \
    G0 = h0_; G1 = h1_; G2 = h2_; G3 = h3_; \
    COL_TURN(b, a) }

// A turn of a chain over sub-steps: the term of the sub-step whose factors (E01, E23) and d (DV) the turn before has prepared.
#define SUB_SUMS(lo_, hi_, S_) { lo_ = MAC2(E01##S_, DV##S_, DV##S_, lo_); hi_ = MAC2(E23##S_, DV##S_, DV##S_, hi_); }
#define XY_TURN(S_, N_) { \
    const bool old_ = jn < u0; \
    PT##N_ = PAT_AT(pa); \
    DV##N_ = v_f32_ld_l_v_b(da); \
    DV##N_ = v_f32_ld_tnsr_b(dc, P, 0, DV##N_, old_, 0); \
    SUB_FACTORS(S_, N_) \
    SUB_SUMS(x01, x2y, S_) \
    jn += 1; dc[1] += 1; pa += 256; da += 256; }

// Tokens i0..i0+n-1 of the call, which are tokens t0.. of the chunk in `slot` (t0 + n <= 16): KP, P and o of each.
// keep = E_tok[t0 - 1]; returns E_tok[t0 + n - 1]. with_s: A and B are sums with S[slot] (else they come from AB). store: KP and
// P are kept. cols_after: COLS holds the columns after the last token.
static inline float64 run_tokens(tensor q, tensor k, tensor v, tensor eg, tensor beta, tensor S, tensor KP, tensor P, tensor o,
                                 int h, int ln, int slot, int i0, int t0, int n, float64 keep,
                                 bool with_s, bool store, bool cols_after) {
    const int64 lane = (int64)V_LANE_ID_32;
    const int u0 = 3 * t0;
    const float64 zero = 0.f;
    const uchar256 hpat = PAT_AT(LOCAL(PATS, h & 15));
    const uchar256 pat15 = PAT_AT(LOCAL(PATS, 15));
#pragma nounroll
    for (int i = 0; i < n; ++i) {
        const int tok = i0 + i;
        const int t = t0 + i;
        const int ubase = 3 * t;
        const bool last = i == n - 1;
        // A column comes from KP for the first token of the launch in a chunk that has rows, else from COLS (zeros in a new chunk).
        const bool from_kp = i == 0 && t0 > 0;
        if (i == 0 && t0 == 0) {
#pragma unroll 8
            for (int c = 0; c < 128; ++c) COLS[c] = 0.f;
        }
        const bool to_kp = last && store, to_loc = !last || cols_after;
        const bool64 m0 = v_i32_cmp_eq_b(lane, ubase), m1 = v_i32_cmp_eq_b(lane, ubase + 1), m2 = v_i32_cmp_eq_b(lane, ubase + 2);

        float128 a01 = zero_pair(), a2b = zero_pair(), c01 = zero_pair(), c2r = zero_pair();
        int5 cs = {0, 0, h, slot, ln}, cl = {0, 0, h, slot, ln};
        unsigned la = LOCAL(COLS, 0);
#pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            const int5 k0c = {64 * hf, 0, h, tok, ln};
            const int5 k1c = {64 * hf, 1, h, tok, ln};
            const int5 k2c = {64 * hf, 2, h, tok, ln};
            const int5 qc  = {64 * hf, h, tok, ln, 0};
            const float64 x0 = v_f32_ld_tnsr_b(k0c, k);
            const float64 x1 = v_f32_ld_tnsr_b(k1c, k);
            const float64 x2 = v_f32_ld_tnsr_b(k2c, k);
            const float64 x3 = v_f32_ld_tnsr_b(qc, q);
            cl[1] = 64 * hf;
            float64 SVa = v_f32_ld_tnsr_b(cl, S, 0, zero, with_s, 0), SVb;
            float64 COLa = v_f32_ld_l_v_b(la), COLb;
            COLa = v_f32_ld_tnsr_b(cl, KP, 0, COLa, from_kp, 0);
            uchar256 PTb = PAT_AT(LOCAL(PATS, 0)), PTa = PAT_AT(LOCAL(PATS, 1));
            int5 kr = {0, 128 + 2 * ubase + hf, h, slot, ln};
            v_f32_st_tnsr(kr, KP, x0, 0, store, 0);
            kr[1] += 2;
            v_f32_st_tnsr(kr, KP, x1, 0, store, 0);
            kr[1] += 2;
            v_f32_st_tnsr(kr, KP, x2, 0, store, 0);

            float64 G0 = DG(x0, 0), G1 = DG(x1, 0), G2 = DG(x2, 0), G3 = DG(x3, 0);
            float128 E01a, E23a, E01b, E23b;
            SUB_FACTORS(b, a)
            COLa = v_f32_mov_vb(E01a.v1, 0, COLa, m0, 0);
            COLa = v_f32_mov_vb(E01a.v2, 0, COLa, m1, 0);
            COLa = v_f32_mov_vb(E23a.v1, 0, COLa, m2, 0);
            cs[1] = 64 * hf;
            cl[1] = 64 * hf + 1;
            unsigned pa;
            COL_GROUP(1)
            COL_GROUP(2)
            COL_GROUP(3)
            COL_PAIRS
            COL_KEEP(b)
            COL_SUMS(b)
            la += 256;
        }
        float64 a0 = a01.v1, a1 = a01.v2, a2 = a2b.v1, b0 = a2b.v2;
        if (!with_s) {
            a0 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 0)); a1 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 1));
            a2 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 2)); b0 = v_f32_ld_l_v_b(LOCAL(AB, 48 + i));
        }

        // Extract scalar eg[tok, h] and beta[tok, h, 0..2] broadcast to all 64 lanes.
        float64 egv = ELEM(v_f32_ld_tnsr_b((int5){0, tok, ln, 0, 0}, eg), hpat);
        float64 bt0 = ELEM(v_f32_ld_tnsr_b((int5){0, 0, tok, ln, 0}, beta), hpat);
        float64 bt1 = ELEM(v_f32_ld_tnsr_b((int5){0, 1, tok, ln, 0}, beta), hpat);
        float64 bt2 = ELEM(v_f32_ld_tnsr_b((int5){0, 2, tok, ln, 0}, beta), hpat);
#define GET_GATES(dg_) { egv = DG(egv, dg_); bt0 = DG(bt0, dg_); bt1 = DG(bt1, dg_); bt2 = DG(bt2, dg_); }
        BY_GROUP(h >> 4, GET_GATES)
#undef GET_GATES

        const float64 x = keep * egv;
        const float64 G = DG(ELEM(x, pat15), 3);
        const bool64 is_self = v_i32_cmp_geq_b(lane, ubase) & v_i32_cmp_less_b(lane, ubase + 3);
        const float64 e = v_f32_mov_vb(1.f, 0, x, is_self, 0);
        keep = e;
        v_f32_st_tnsr((int5){0, 48 + t, h, slot, ln}, P, e, 0, store, 0);

        // ~(E C) of the three sub-steps and ~(E R), and their own lanes 3t, 3t+1, 3t+2 in every lane
        const float128 w01 = grid_products(c01, e), w2r = grid_products(c2r, e);
        float64 l1a, l2a, lra, l2b, lrb, lrc;
        {
            const uchar256 p_ = PAT_AT(LOCAL(PATS, ubase & 15));
            l1a = ELEM(w01.v2, p_); l2a = ELEM(w2r.v1, p_); lra = ELEM(w2r.v2, p_);
#define SELF(dg_) { l1a = DG(l1a, dg_); l2a = DG(l2a, dg_); lra = DG(lra, dg_); }
            BY_GROUP(ubase >> 4, SELF)
#undef SELF
        }
        {
            const uchar256 p_ = PAT_AT(LOCAL(PATS, (ubase + 1) & 15));
            l2b = ELEM(w2r.v1, p_); lrb = ELEM(w2r.v2, p_);
#define SELF(dg_) { l2b = DG(l2b, dg_); lrb = DG(lrb, dg_); }
            BY_GROUP((ubase + 1) >> 4, SELF)
#undef SELF
        }
        {
            const uchar256 p_ = PAT_AT(LOCAL(PATS, (ubase + 2) & 15));
            lrc = ELEM(w2r.v2, p_);
#define SELF(dg_) { lrc = DG(lrc, dg_); }
            BY_GROUP((ubase + 2) >> 4, SELF)
#undef SELF
        }
        const float64 v0 = v_f32_ld_tnsr_b((int5){0, 0, h, tok, ln}, v);
        const float64 v1 = v_f32_ld_tnsr_b((int5){0, 1, h, tok, ln}, v);
        const float64 v2 = v_f32_ld_tnsr_b((int5){0, 2, h, tok, ln}, v);

        // X[ubase+0..2] and Y[t] over all earlier sub-steps j = 0..ubase-1 (stored P, then local DN).
        float128 x01 = zero_pair(), x2y = zero_pair();
        float64 r0 = w01.v1, r1 = w01.v2, r2 = w2r.v1, r3 = w2r.v2;
        const int ng = (ubase + 15) >> 4;
        int5 dc = {0, 0, h, slot, ln};
#pragma nounroll
        for (int g = 0; g < ng; ++g) {
            float64 G0, G1, G2, G3;
            G0_OF(G0, r0) G0_OF(G1, r1) G0_OF(G2, r2) G0_OF(G3, r3)
            const int lo = 16 * g;
            const int hi = ubase < (lo + 16) ? ubase : (lo + 16);
            dc[1] = lo;
            float64 DVa = v_f32_ld_l_v_b(LOCAL(DN, lo)), DVb;
            DVa = v_f32_ld_tnsr_b(dc, P, 0, DVa, lo < u0, 0);
            uchar256 PTb = PAT_AT(LOCAL(PATS, 0)), PTa = PAT_AT(LOCAL(PATS, 1));
            float128 E01a, E23a, E01b, E23b;
            SUB_FACTORS(b, a)
            unsigned pa = LOCAL(PATS, 2), da = LOCAL(DN, lo + 1);
            int jn = lo + 1;
            dc[1] = lo + 1;
            const int pairs = (hi - lo) >> 1;
#pragma nounroll
            for (int p_ = 0; p_ < pairs; ++p_) { XY_TURN(a, b) XY_TURN(b, a) }
            if ((hi - lo) & 1) XY_TURN(a, b)
        }
        float64 sx0 = x01.v1, sx1 = x01.v2, sx2 = x2y.v1, sy0 = x2y.v2;

        // Intra-token 3 Householder steps (ubase, ubase+1, ubase+2) in exact sequential order.
        sx0 = v_f32_mac_b(G, a0, sx0);
        const float64 d0 = grid_product(v0 - sx0, bt0);
        sx1 = v_f32_mac_b(d0, l1a, sx1);
        sx2 = v_f32_mac_b(d0, l2a, sx2);
        sy0 = v_f32_mac_b(d0, lra, sy0);

        sx1 = v_f32_mac_b(G, a1, sx1);
        const float64 d1 = grid_product(v1 - sx1, bt1);
        sx2 = v_f32_mac_b(d1, l2b, sx2);
        sy0 = v_f32_mac_b(d1, lrb, sy0);

        sx2 = v_f32_mac_b(G, a2, sx2);
        const float64 d2 = grid_product(v2 - sx2, bt2);
        sy0 = v_f32_mac_b(d2, lrc, sy0);

        // Token output o[tok] = fma(G, B[t], Y[t]) + 0.0f
        const float64 out = v_f32_mac_b(G, b0, sy0) + 0.f;
        int5 pc = {0, ubase, h, slot, ln};
        v_f32_st_l_v(LOCAL(DN, ubase + 0), d0);
        v_f32_st_tnsr(pc, P, d0, 0, store, 0);
        pc[1] += 1;
        v_f32_st_l_v(LOCAL(DN, ubase + 1), d1);
        v_f32_st_tnsr(pc, P, d1, 0, store, 0);
        pc[1] += 1;
        v_f32_st_l_v(LOCAL(DN, ubase + 2), d2);
        v_f32_st_tnsr(pc, P, d2, 0, store, 0);
        v_f32_st_tnsr((int5){0, h, tok, ln, 0}, o, out);
    }
    return keep;
}

// Sixteen sub-steps of the Z chains of four columns; the last turn prepares the first sub-step of the group NEXT.
#define Z_TURN(S_, N_) { \
    PT##N_ = PAT_AT(pa); \
    DV##N_ = v_f32_ld_l_v_b(da); \
    SUB_FACTORS(S_, N_) \
    SUB_SUMS(z01, z23, S_) \
    pa += 256; da += 256; }
#define Z_PAIRS { pa = LOCAL(PATS, 2); _Pragma("nounroll") for (int e_ = 0; e_ < 7; ++e_) { Z_TURN(a, b) Z_TURN(b, a) } Z_TURN(a, b) }
#define Z_GROUP(NEXT) { \
    const float64 h0_ = DG(X01.v1, NEXT), h1_ = DG(X01.v2, NEXT), h2_ = DG(X23.v1, NEXT), h3_ = DG(X23.v2, NEXT); \
    Z_PAIRS \
    G0 = h0_; G1 = h1_; G2 = h2_; G3 = h3_; \
    Z_TURN(b, a) }

// Compute next state S[into] = ~fma(G[15], S[par], Z), where Z[c] = sum_{u=0..47} ~(e_last[u] * k[u][c]) * d[u].
// COLS holds the chunk's columns, so ~(e_last k[.][c]) is one product per column; four columns run their chains together.
// Simultaneously accumulates A_next[0..3*nb-1] and B_next[0..nb-1] for post-boundary call tokens ib..ib+nb-1
// directly from registers holding S[into] into AB[0..3*nb-1] and AB[48..48+nb-1] (ZERO read-back of S[into]!).
static inline void next_state(tensor S, tensor q, tensor k, tensor P,
                              int h, int ln, int par, int into, float64 e_last, int u0, int ib, int nb) {
    const float64 G = DG(ELEM(e_last, PAT_AT(LOCAL(PATS, 15))), 3);
    // d of the sub-steps of earlier launches (this launch's are in DN already)
    int5 dc = {0, 0, h, par, ln};
#pragma unroll 4
    for (int u = 0; u < u0; ++u) { dc[1] = u; v_f32_st_l_v(LOCAL(DN, u), v_f32_ld_tnsr_b(dc, P)); }
    for (int i = 0; i < nb; ++i) {
        AB[3 * i + 0] = 0.f; AB[3 * i + 1] = 0.f; AB[3 * i + 2] = 0.f; AB[48 + i] = 0.f;
    }
    int5 from = {0, 0, h, par, ln}, to = {0, 0, h, into, ln};
    float128 X01, X23, z01, z23, E01a, E23a, E01b, E23b;
    float64 G0, G1, G2, G3, DVa, DVb;
    uchar256 PTa, PTb;
    unsigned pa, da;
// The start of four columns' chains: ~(e_last k[.][c]), the first group's rows and the first sub-step's factors.
#define Z_BEGIN(c_) { \
    const unsigned ca_ = LOCAL(COLS, c_); \
    const float64 k0_ = v_f32_ld_l_v_b(ca_), k1_ = v_f32_ld_l_v_b(ca_ + 256), k2_ = v_f32_ld_l_v_b(ca_ + 512), k3_ = v_f32_ld_l_v_b(ca_ + 768); \
    PTb = PAT_AT(LOCAL(PATS, 0)); \
    DVa = v_f32_ld_l_v_b(LOCAL(DN, 0)); \
    PTa = PAT_AT(LOCAL(PATS, 1)); \
    X01 = grid_products(pair(k0_, k1_), e_last); X23 = grid_products(pair(k2_, k3_), e_last); \
    z01 = zero_pair(); z23 = zero_pair(); \
    G0 = DG(X01.v1, 0); G1 = DG(X01.v2, 0); G2 = DG(X23.v1, 0); G3 = DG(X23.v2, 0); \
    SUB_FACTORS(b, a) \
    da = LOCAL(DN, 1); }
    Z_BEGIN(0)
#pragma nounroll
    for (int c0 = 0; c0 < 128; c0 += 4) {
        Z_GROUP(1)
        Z_GROUP(2)
        Z_PAIRS
        // The end of these four columns, and under it the start of the next four (the last turn starts the first again, unused).
        from[1] = c0;
        const float64 o0_ = v_f32_ld_tnsr_b(from, S);
        from[1] = c0 + 1;
        const float64 o1_ = v_f32_ld_tnsr_b(from, S);
        from[1] = c0 + 2;
        const float64 o2_ = v_f32_ld_tnsr_b(from, S);
        from[1] = c0 + 3;
        const float64 o3_ = v_f32_ld_tnsr_b(from, S);
        const float128 f01 = MAC2(E01b, DVb, DVb, z01), f23 = MAC2(E23b, DVb, DVb, z23);
        const float64 s0 = on_grid(v_f32_mac_b(G, o0_, f01.v1));
        const float64 s1 = on_grid(v_f32_mac_b(G, o1_, f01.v2));
        const float64 s2 = on_grid(v_f32_mac_b(G, o2_, f23.v1));
        const float64 s3 = on_grid(v_f32_mac_b(G, o3_, f23.v2));
        Z_BEGIN(c0 < 124 ? c0 + 4 : 0)
        to[1] = c0;
        v_f32_st_tnsr(to, S, s0);
        to[1] = c0 + 1;
        v_f32_st_tnsr(to, S, s1);
        to[1] = c0 + 2;
        v_f32_st_tnsr(to, S, s2);
        to[1] = c0 + 3;
        v_f32_st_tnsr(to, S, s3);

        // Carry into post-boundary tokens (0..nb-1) from registers s0..s3 (no reload from S[into]!).
        const int hf = c0 >> 6, g = (c0 >> 4) & 3, qb = c0 & 15;
#pragma nounroll
        for (int i = 0; i < nb; ++i) {
            const int tok = ib + i;
            const uchar256 p0 = PAT_AT(LOCAL(PATS, qb)), p1 = PAT_AT(LOCAL(PATS, qb + 1));
            const uchar256 p2 = PAT_AT(LOCAL(PATS, qb + 2)), p3 = PAT_AT(LOCAL(PATS, qb + 3));
            float64 k0 = v_f32_ld_tnsr_b((int5){64 * hf, 0, h, tok, ln}, k);
            float64 k1 = v_f32_ld_tnsr_b((int5){64 * hf, 1, h, tok, ln}, k);
            float64 k2 = v_f32_ld_tnsr_b((int5){64 * hf, 2, h, tok, ln}, k);
            float64 qv = v_f32_ld_tnsr_b((int5){64 * hf, h, tok, ln, 0}, q);
            float64 a0 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 0)), a1 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 1));
            float64 a2 = v_f32_ld_l_v_b(LOCAL(AB, 3 * i + 2)), b0 = v_f32_ld_l_v_b(LOCAL(AB, 48 + i));
#define TURN4(dg_) { k0 = DG(k0, dg_); k1 = DG(k1, dg_); k2 = DG(k2, dg_); qv = DG(qv, dg_); }
            BY_GROUP(g, TURN4)
#undef TURN4
            a0 = v_f32_mac_b(s0, ELEM(k0, p0), a0); a0 = v_f32_mac_b(s1, ELEM(k0, p1), a0);
            a0 = v_f32_mac_b(s2, ELEM(k0, p2), a0); a0 = v_f32_mac_b(s3, ELEM(k0, p3), a0);
            a1 = v_f32_mac_b(s0, ELEM(k1, p0), a1); a1 = v_f32_mac_b(s1, ELEM(k1, p1), a1);
            a1 = v_f32_mac_b(s2, ELEM(k1, p2), a1); a1 = v_f32_mac_b(s3, ELEM(k1, p3), a1);
            a2 = v_f32_mac_b(s0, ELEM(k2, p0), a2); a2 = v_f32_mac_b(s1, ELEM(k2, p1), a2);
            a2 = v_f32_mac_b(s2, ELEM(k2, p2), a2); a2 = v_f32_mac_b(s3, ELEM(k2, p3), a2);
            b0 = v_f32_mac_b(s0, ELEM(qv, p0), b0); b0 = v_f32_mac_b(s1, ELEM(qv, p1), b0);
            b0 = v_f32_mac_b(s2, ELEM(qv, p2), b0); b0 = v_f32_mac_b(s3, ELEM(qv, p3), b0);
            v_f32_st_l_v(LOCAL(AB, 3 * i + 0), a0); v_f32_st_l_v(LOCAL(AB, 3 * i + 1), a1);
            v_f32_st_l_v(LOCAL(AB, 3 * i + 2), a2); v_f32_st_l_v(LOCAL(AB, 48 + i), b0);
        }
    }
}

void main(tensor q, tensor k, tensor v, tensor eg, tensor beta,
          tensor cursor, tensor valid, tensor S, tensor KP, tensor P, tensor o, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int slots = get_dim_size(S, 3);
    for (int e = 0; e < 18; ++e) PATS[e] = (float64)pat_of(e & 15);

    for (int ln = idx[1]; ln < idx[1] + isz[1]; ++ln) {
        const int cur = s_i32_ld_g(gen_addr((int5){ln, 0, 0, 0, 0}, cursor));
        const int nv  = s_i32_ld_g(gen_addr((int5){ln, 0, 0, 0, 0}, valid));
        const int Te  = (nv > 0 && nv < T) ? nv : T;
        const int t0  = cur & (GDP_TOK - 1);
        const int par = slots > 1 ? ((cur >> 4) & 1) : 0;
        const int into = slots > 1 ? (par ^ 1) : 0;
        const int na  = (t0 + Te <= GDP_TOK) ? Te : (GDP_TOK - t0);
        const int nb  = Te - na;

        for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
            if (Te > 0) {
                const bool reaches_end = (t0 + na == GDP_TOK);
                // In 2-slot rollback mode a drafted step that crosses the chunk boundary can still
                // roll back inside chunk `par`, so always persist KP[par] and P[par].
                const bool keep_pending = (slots > 1) || !reaches_end;
                // Chunk 0 (tokens 0..na-1, starting at offset t0)
                float64 keep;
                if (t0 == 0) {
                    keep = e_first();
                } else {
                    const int5 ec = {0, 48 + t0 - 1, h, par, ln};
                    keep = v_f32_ld_tnsr_b(ec, P);
                }
                const float64 e_end = run_tokens(q, k, v, eg, beta, S, KP, P, o, h, ln, par, 0, t0, na, keep,
                                                 true, keep_pending, reaches_end);
                if (reaches_end) {
                    // Produce S[into] and carry A/B for any post-boundary tokens (na..Te-1) directly in VLM AB.
                    next_state(S, q, k, P, h, ln, par, into, e_end, 3 * t0, na, nb);
                    if (nb > 0) run_tokens(q, k, v, eg, beta, S, KP, P, o, h, ln, into, na, 0, nb, e_first(), false, true, false);
                }
            }
            // Zero padded outputs [Te, T) so no stale workspace data leaks.
            const float64 z = 0.f;
            for (int t = Te; t < T; ++t) {
                v_f32_st_tnsr((int5){0, h, t, ln, 0}, o, z);
            }
        }
    }
}
