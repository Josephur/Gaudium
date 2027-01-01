// gdn_grid: the gated DeltaNet recurrence of gdn_grid.h, in a step of T rows from any position.
//
// The state is stored once per chunk, in two slots: chunk n (positions 64 n .. 64 n + 63) reads slot n mod 2 and leaves the state behind
// it in the other one. The rows since then are pending: a step keeps their k, d and E, and later steps read them. A step takes its rows
// chunk by chunk. It reads the state once per four rows and adds the pending rows' part, and stores a state only when its rows reach the
// end of a chunk. The rows behind that end need the state just made. A load of what the same launch has stored may bring the old bytes, on
// the card even behind a fence. So next_state takes these rows' sums over the new state from its registers, while it makes it (up to CARRY
// rows; a tile makes the state again for more). No launch loads what it has stored.
// Tensors of one slot serve steps that take no row back: every chunk uses it, and its end writes the next state over the last.
//
//  0 q  1 k  2 v  {128, HV, T}    3 eg  4 beta {64, T} (lane = value head)
//  5 cursor {1}: the position of row 0
//  6 word {1}: bits 24 to 30: how many rows of a padded prompt step are the prompt's, or 0. The others get zeros in o.
//  7 S    {128, 128, HV, SLOTS}   in place: lane v, row c. SLOTS is 2, or 1 as above
//  8 KP   {64, 256, HK, SLOTS}    in place, per chunk mod SLOTS: rows 0..127 k[u][c] with lane u and row c, then k by rows
//  9 P    {64, 192, HV, SLOTS}    in place, per chunk mod SLOTS: 2 t + half: d[t], 128 + t: E[t]
// 10 o    {128, HV, T}
// Scalar: T, 64 at most: a step meets one chunk end.
//
// Rows a step drafted and did not get accepted stay in KP, P and the other state behind the accepted ones. No later row reads them before
// its own step has written them again. So a step may run twice, and nothing depends on where the step before it began.
// -DTILE builds gdn_grid_tile for steps of more than 16 rows: the same operations with other local memory.
// -DTILE -DWIDE builds gdn_grid_wide for prompt tiles of whole chunks that start on one. They leave no pending rows, and hand the state
// on instead of changing it, so that several of them fit in one program:
//  0 to 4 as above   5 S of the first chunk {128, 128, HV}   6 S behind the last one, likewise   7 o
// Index space {HK}: a point is a key head with its GDN_REP value heads.
#include "gdn_shape.h"
#include "gdn_grid.h"

#ifdef TILE
#define HEADS 1                            // it needs the local memory of C and R for the next state, and makes them again for every head
#define HEAD_ROWS 0
#else
#define HEADS GDN_REP
#define HEAD_ROWS ROWS
#endif

// Local memory, in vectors. The compiler keeps what does not fit the registers in the rest. The names with _ are the places while the rows
// behind a chunk's end are computed: beside `own`, the d of the A rows in front of it, which next_state reads.
#ifdef TILE
#define CARRY 8                            // rows whose sums over the new state one next_state takes
#define LAST 297
#define CR LM                              // [2 row]: C, [2 row + 1]: R of this launch's rows
#define DN (LM + 128)                      // [2 row + half]: d of this launch's rows
#define KPV (LM + 128)                     // k by columns while C and R are made
#define AB (LM + 256)                      // [4 row]: A, B of four rows of one value head
#define KQ (LM + 272)                      // [2 row]: k, q of four rows
#define XV LM                              // while the next state is made: ~(E k) of the chunk's 64 rows, half a row each
#define OWN(A, h) DN                       // (one value head at a time)
#define KPV_ LM
#define AB_(A, B) (LM + 64)                // [4 row], CARRY rows
#define CR_(A, B) (LM + 256)               // CARRY rows
#define DN_(A) (LM + 128 + 2 * (A))        // the d of all rows behind the end: with the A rows in front no more than 64
#else
#if GDN_REP > 3
#error "KQ and LAST_E overlap with more than three value heads per key head"
#endif
#define ROWS 16
#define CARRY ROWS
#define CR LM
#define DN (LM + 32)
#define AB (LM + 64)                       // [4 (ROWS head + row)]: A, B of this launch's rows, for the value heads of a key head
#define KPV (LM + 32)                      // (before AB)
#define KQ (LM + (GDN_REP > 2 ? 64 + 64 * GDN_REP : 224))
#define LAST (GDN_REP > 2 ? 64 + 64 * GDN_REP + 27 : 250)
#define XV LM
#define OWN(A, h) (LM + 128 + 2 * (A) * (h)) // [2 row + half]: d of the A rows of value head h of a key head
#define KPV_ LM
#define DN_(A) (LM + 64)
#define CR_(A, B) OWN(A, GDN_REP)
#define AB_(A, B) (CR_(A, B) + 2 * (B))    // (A + B <= 16: all three are 96 vectors at most and end below KQ)
#endif
#define LAST_E (LM + LAST - 16 - HEADS)    // [head]: the stored E row of the last row in front of the end
#define PATS (LM + LAST - 16)              // pat_of(0..15)
__local__ float64 LM[LAST];
#define PAT(e) ((uchar256)PATS[e])

#ifdef TILE
#define KEEP_D(...)
#else
#define KEEP_D(...) __VA_ARGS__            // d takes the place of A in AB, for the next state
#endif
#ifdef WIDE
#define PENDING(...)
#else
#define PENDING(...) __VA_ARGS__           // what only a step that takes part of a chunk does
#endif
#define EACH(M) { M(0) if (R > 1) { M(1) } if (R > 2) { M(2) M(3) } }
// One row's sums wait for themselves: more of their loop at once hides it. Four rows fill the units, and the registers.
#ifdef TILE
#define FOUR_ROWS "nounroll"               // a tile has no local memory to spare for more (state_sums and keep_k fit unrolled)
#define OWN_ROWS "unroll 2"
#else
#define FOUR_ROWS "unroll 2"
#define OWN_ROWS "nounroll"                // (few of them, and the text has to stay below 64 KiB)
#endif
#define LOOP(i, from, to, ...) { if (R > 1) { _Pragma(FOUR_ROWS) for (int i = (from); i < (to); ++i) __VA_ARGS__ } \
        else { _Pragma("unroll 4") for (int i = (from); i < (to); ++i) __VA_ARGS__ } }
#define ROWS_OF(j, from) _Pragma("unroll") for (int j = (from); j < R; ++j)
// M(g) for the dual group a lane lies in: one branch for all vectors that are read at the same lane.
#define BY_GROUP(group, M) { const int g_ = (group); if (g_ < 2) { if (g_ == 0) { M(0) } else { M(1) } } else { if (g_ == 2) { M(2) } else { M(3) } } }
#define EIGHT(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
// A loop over the four dual groups g of some vectors takes group 0 of each and turns it by one group: after the loop it is as before.
#define GROUPS _Pragma("nounroll") for (int g = 0; g < 4; ++g)
#define G0_OF(to, x) { const float64 y_ = (x); to = DG(y_, 0); (x) = v_f32_mov_dual_group_all_b(y_, 0xFFFFFFFF, 1, 2, 3, 0, WRA, y_); }

// k of call rows i0..i0+n-1 (lanes t0...) into the chunk's columns `cols`, and with `store` into KP by columns and by rows: once the last
// pass over a key head has loaded them.
static inline void keep_k(tensor k, tensor KP, int kh, int par, int i0, int n, int t0, __local__ float64* cols, bool store) {
    PENDING(int5 kc = {0, 0, kh, par, 0};
    _Pragma("unroll 8") for (int c = 0; c < 128; ++c) { kc[1] = c; cols[c] = v_f32_ld_tnsr_b(kc, KP); })
    // (sixteen columns at a time: a move waits for its own load and for nothing else)
    uchar256 pat[16];
    _Pragma("unroll") for (int e = 0; e < 16; ++e) pat[e] = PAT(e);
    for (int i = 0; i < n; ++i) {
        const int t = t0 + i;
        const bool64 mine = v_i32_cmp_eq_b((int64)V_LANE_ID_32, t);
#pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            int5 vc = {64 * hf, kh * GDN_REP, i0 + i, 0, 0};
            float64 x = v_f32_ld_tnsr_b(vc, k), xg;
            PENDING(kc[1] = 128 + 2 * t + hf; v_f32_st_tnsr(kc, KP, x, 0, store);)
            GROUPS {
                __local__ float64* at = cols + 64 * hf + 16 * g;
                G0_OF(xg, x)
                float64 to[16];
                _Pragma("unroll") for (int e = 0; e < 16; ++e) to[e] = at[e];
                _Pragma("unroll") for (int e = 0; e < 16; ++e) to[e] = v_f32_shuffle_vb(xg, pat[e], 0, to[e], mine);
                _Pragma("unroll") for (int e = 0; e < 16; ++e) at[e] = to[e];
            }
        }
    }
    PENDING(_Pragma("unroll 8") for (int c = 0; c < 128; ++c) { kc[1] = c; v_f32_st_tnsr(kc, KP, cols[c], 0, store); })
}

// C and R of R rows against every column of `cols`. The lanes of rows not in the chunk yet hold leftovers nobody reads.
template <int R> static inline void inner(tensor q, tensor k, int kh, int i, const __local__ float64* cols, __local__ float64* cr) {
    float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
    for (int hf = 0; hf < 2; ++hf) {
        int5 vc = {64 * hf, kh * GDN_REP, 0, 0, 0};
        float64 kr, qr;
#define LOADKQ(j) vc[2] = i + j; kr = v_f32_ld_tnsr_b(vc, k); qr = v_f32_ld_tnsr_b(vc, q); if (R > 1) { KQ[2 * j] = kr; KQ[2 * j + 1] = qr; }
#define KQ_G(j) if (R > 1) { G0_OF(kg##j, KQ[2 * j]) G0_OF(qg##j, KQ[2 * j + 1]) } else { G0_OF(kg##j, kr) G0_OF(qg##j, qr) }
        EACH(LOADKQ)
#define INNER(j) a##j = MAC2(kk, ELEM(kg##j, pat), ELEM(qg##j, pat), a##j);
        GROUPS {
            float64 kg0, kg1, kg2, kg3, qg0, qg1, qg2, qg3;
            EACH(KQ_G)
            LOOP(e, 0, 16, { const uchar256 pat = PAT(e); const float64 x = cols[64 * hf + 16 * g + e];
                const float128 kk = pair(x, x); EACH(INNER) })
        }
    }
#define SAVECR(j) cr[2 * j] = a##j.v1; cr[2 * j + 1] = a##j.v2;
    EACH(SAVECR)
}

#define TURN(g) kg = DG(kg, g); qg = DG(qg, g);
#define CARRY_ON(j) { const float64 kb = ELEM(kg, p##j), qb = ELEM(qg, p##j); a = MAC2(r##j, kb, kb, a); b = MAC2(r##j, qb, qb, b); }
// The state behind a chunk whose 64 rows are known, into slot `into` with `store`. e63 is the stored E row of row 63. Rows t0.. are this
// launch's, its call rows i0..: their k is read from the input and their d from `own`. The rows before them come from KP and P. Eight rows
// c at a time over all rows u, in order: their sixteen sums stay in registers and are far enough apart that none waits for itself.
// The state goes on from there into A and B of call rows ib..ib+n-1 (n <= CARRY), into ab[4 row], as in state_sums: c ascends.
static inline void next_state(tensor S, tensor q, tensor k, tensor KP, tensor P, int h, int par, int into, bool store, float64 e63, int i0, int t0,
                              const __local__ float64* own, int ib, int n, __local__ float64* ab) {
    const float64 G = lane_of(e63, CHUNK - 1);
    float64 e = v_f32_sel_eq_i32_b((int64)V_LANE_ID_32, CHUNK - 1, 1.f, e63);
#pragma nounroll
    for (int m = 0; m < 4 * n; ++m) ab[m] = 0.f;
#pragma nounroll
    for (int hf = 0; hf < 2; ++hf) {
        GROUPS {
            float64 eg;
            G0_OF(eg, e)
            const int lo = 16 * g;
#define EK(u, x) XV[u] = grid_product(ELEM(eg, PAT((u) & 15)), x);
            PENDING(const int old = s_i32_min(t0, lo + 16);
            _Pragma("unroll 4") for (int u = lo; u < old; ++u) { const int5 kc = {0, 128 + 2 * u + hf, h / GDN_REP, par, 0}; EK(u, v_f32_ld_tnsr_b(kc, KP)) })
#pragma nounroll
            for (int u = s_i32_max(t0, lo); u < lo + 16; ++u) { const int5 kc = {64 * hf, h / GDN_REP * GDN_REP, i0 + u - t0, 0, 0}; EK(u, v_f32_ld_tnsr_b(kc, k)) }
        }
#pragma nounroll
        for (int i = 0; i < 8; ++i) {          // rows c 0..7 of a dual group, then 8..15: every second pass turns XV by one group
            const int g = i >> 1, odd = i & 1, c0 = 64 * hf + 8 * i;
#define SUM8(j) const uchar256 p##j = PAT(8 * odd + j); float128 r##j = {0};
            EIGHT(SUM8)
            float64 b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#define TAKE_B(b, j) b = v_f32_shuffle_b(x, p##j, 0, b);
#define ADD_D(b, j) r##j = MAC2(d, b, b, r##j);
#define FOUR(M, i, j, k, l) M(b0, i) M(b1, j) M(b2, k) M(b3, l)
#define ADD_ROW(d1, d2) { const float64 x_ = XV[u], x = DG(x_, 0); XV[u] = v_f32_mov_dual_group_all_b(x_, 0xFFFFFFFF, 1, 2, 3, 0, WRA, x_, odd); \
                const float128 d = pair(d1, d2); FOUR(TAKE_B, 0, 1, 2, 3) FOUR(ADD_D, 0, 1, 2, 3) FOUR(TAKE_B, 4, 5, 6, 7) FOUR(ADD_D, 4, 5, 6, 7) }
            PENDING(int5 d0c = {0, 0, h, par, 0}, d1c = {0, 1, h, par, 0};
            _Pragma("unroll 4") for (int u = 0; u < t0; ++u) { ADD_ROW(v_f32_ld_tnsr_b(d0c, P), v_f32_ld_tnsr_b(d1c, P)) d0c[1] += 2; d1c[1] += 2; })
            _Pragma(OWN_ROWS) for (int u = t0; u < CHUNK; ++u) ADD_ROW(own[2 * (u - t0)], own[2 * (u - t0) + 1])
            int5 from = {0, 0, h, par, 0}, to = {0, 0, h, into, 0};
#define PUT8(j) from[1] = c0 + j; to[1] = from[1]; \
            from[0] = 0; to[0] = 0; r##j.v1 = on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(from, S), r##j.v1)); v_f32_st_tnsr(to, S, r##j.v1, 0, store); \
            from[0] = 64; to[0] = 64; r##j.v2 = on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(from, S), r##j.v2)); v_f32_st_tnsr(to, S, r##j.v2, 0, store);
            EIGHT(PUT8)
            PENDING(_Pragma("nounroll") for (int m = 0; m < n; ++m) {
                const int5 vc = {64 * hf, h / GDN_REP * GDN_REP, ib + m, 0, 0};
                float64 kg = v_f32_ld_tnsr_b(vc, k), qg = v_f32_ld_tnsr_b(vc, q);
                BY_GROUP(g, TURN)
                __local__ float64* at = ab + 4 * m;
                float128 a = pair(at[0], at[1]), b = pair(at[2], at[3]);
                EIGHT(CARRY_ON)
                at[0] = a.v1; at[1] = a.v2; at[2] = b.v1; at[3] = b.v2;
            })
        }
    }
}

// The state's part of A and B of call rows i..i+R-1 for value heads h0..h0+H-1 of one key head, into ab[4 (HEAD_ROWS head + row)]. The heads
// share the shuffled elements of k and q. Not for rows behind a state this launch makes: next_state has their sums.
template <int R, int H> static inline void state_sums(tensor S, tensor q, tensor k, int h0, int par, int i, __local__ float64* ab) {
    float128 a[H][R], b[H][R];
    _Pragma("unroll") for (int h = 0; h < H; ++h) _Pragma("unroll") for (int j = 0; j < R; ++j) { a[h][j] = (float128){0}; b[h][j] = (float128){0}; }
#pragma nounroll
    for (int hf = 0; hf < 2; ++hf) {
        _Pragma("unroll") for (int j = 0; j < R; ++j) { const int5 vc = {64 * hf, h0, i + j, 0, 0};
            KQ[2 * j] = v_f32_ld_tnsr_b(vc, k); KQ[2 * j + 1] = v_f32_ld_tnsr_b(vc, q); }
        GROUPS {
            float64 kg[R], qg[R];
            _Pragma("unroll") for (int j = 0; j < R; ++j) { G0_OF(kg[j], KQ[2 * j]) G0_OF(qg[j], KQ[2 * j + 1]) }
#define STATE_COLUMN { \
                const uchar256 pat = PAT(e); const int c = 64 * hf + 16 * g + e; \
                float64 kb[R], qb[R]; \
                _Pragma("unroll") for (int j = 0; j < R; ++j) { kb[j] = ELEM(kg[j], pat); qb[j] = ELEM(qg[j], pat); } \
                _Pragma("unroll") for (int h = 0; h < H; ++h) { \
                    const int5 s0c = {0, c, h0 + h, par, 0}, s1c = {64, c, h0 + h, par, 0}; \
                    const float128 s = pair(v_f32_ld_tnsr_b(s0c, S), v_f32_ld_tnsr_b(s1c, S)); \
                    _Pragma("unroll") for (int j = 0; j < R; ++j) { a[h][j] = MAC2(s, kb[j], kb[j], a[h][j]); b[h][j] = MAC2(s, qb[j], qb[j], b[h][j]); } \
                } }
            // (one row leaves room for four columns at once, which hides more of the waiting)
            if (R == 1) { _Pragma("unroll 4") for (int e = 0; e < 16; ++e) STATE_COLUMN }
            else { _Pragma("unroll 2") for (int e = 0; e < 16; ++e) STATE_COLUMN }
        }
    }
    _Pragma("unroll") for (int h = 0; h < H; ++h) _Pragma("unroll") for (int j = 0; j < R; ++j) {
        __local__ float64* at = ab + 4 * (HEAD_ROWS * h + j);
        at[0] = a[h][j].v1; at[1] = a[h][j].v2; at[2] = b[h][j].v1; at[3] = b[h][j].v2;
    }
}

// The rest of call rows i0+i..i0+i+R-1, which are rows t0+i.. of their chunk; the launch's rows begin at call row i0 and row t0.
// `ab`, `cr`: the sums over the state and over the chunk's k of row i and on; dn: the d of the launch's rows of this chunk.
// `before` is the stored E row before them; returns that of the last one.
// (R is read before C: the other order makes tpc-clang read C through S0 right behind a move into it, which the card gets wrong. See
// "What it does not see" in docs/kernel-sim.md.)
template <int R> static inline float64 chunk_sums(tensor v, tensor eg, tensor beta, tensor P, tensor o, int h, int par, int i0, int t0, int i,
                                                  __local__ float64* ab, const __local__ float64* cr, __local__ float64* dn, float64 before) {
    const int t = t0 + i;
    float64 G[R], b[R], wc[R], wr[R], keep = before;
    {   // the head's two gates of every row
        const uchar256 pat = pat_of(h & 15);
        ROWS_OF(j, 0) { const int5 gc = {0, i0 + i + j, 0, 0, 0}; G[j] = ELEM(v_f32_ld_tnsr_b(gc, eg), pat); b[j] = ELEM(v_f32_ld_tnsr_b(gc, beta), pat); }
#define GATES(g) ROWS_OF(j, 0) { G[j] = DG(G[j], g); b[j] = DG(b[j], g); }
        BY_GROUP(h >> 4, GATES)
    }
    ROWS_OF(j, 0) {
        const float64 x = keep * G[j], e = e_coef(x, t + j);
        G[j] = lane_of(x, CHUNK - 1); keep = e_keep(x, e, t + j);
        const float64 r_ = cr[2 * j + 1], c_ = cr[2 * j]; const float128 w = grid_products(pair(c_, r_), e);
        wc[j] = w.v1; wr[j] = w.v2;
        PENDING(const int5 ec = {0, 128 + t + j, h, par, 0}; v_f32_st_tnsr(ec, P, keep);)
    }
    // the chunk's rows before these: stored ones, then this call's
    float128 x[R], y[R];
    ROWS_OF(j, 0) { x[j] = (float128){0}; y[j] = (float128){0}; }
#define ROWSUMS ROWS_OF(j, 0) { const float64 cb = ELEM(cg[j], pat), rb = ELEM(rg[j], pat); x[j] = MAC2(d, cb, cb, x[j]); y[j] = MAC2(d, rb, rb, y[j]); }
    PENDING(int5 d0c = {0, 0, h, par, 0}; int5 d1c = d0c;)
    GROUPS {
        float64 cg[R], rg[R];
        ROWS_OF(j, 0) { G0_OF(cg[j], wc[j]) G0_OF(rg[j], wr[j]) }
        const int lo = 16 * g, hi = s_i32_min(t, lo + 16);
        PENDING(const int old = s_i32_min(t0, lo + 16); LOOP(u, lo, old, { const uchar256 pat = PAT(u & 15); float128 d; d0c[1] = 2 * u; d1c[1] = 2 * u + 1;
            d.v1 = v_f32_ld_tnsr_b(d0c, P); d.v2 = v_f32_ld_tnsr_b(d1c, P); ROWSUMS }))
#pragma nounroll
        for (int u = s_i32_max(t0, lo); u < hi; ++u) {
            const uchar256 pat = PAT(u & 15); const int m = 2 * (u - t0);
            const float128 d = pair(dn[m], dn[m + 1]); ROWSUMS
        }
    }
    // the rows themselves, one after the other: d of row m, then its part in the sums of the rows behind it
#define ROW_ITSELF(m) { \
        const int l = t + m; const uchar256 pat = pat_of(l & 15); \
        float64 cb[R], rb[R]; \
        ROWS_OF(j, m) { cb[j] = ELEM(wc[j], pat); rb[j] = ELEM(wr[j], pat); } \
        BY_GROUP(l >> 4, LANES##m) \
        int5 vc = {0, h, i0 + i + m, 0, 0}; \
        const float64 v0 = v_f32_ld_tnsr_b(vc, v); vc[0] = 64; const float64 v1 = v_f32_ld_tnsr_b(vc, v); \
        x[m] = MAC2(pair(ab[4 * m], ab[4 * m + 1]), G[m], G[m], x[m]); \
        const float128 d = grid_products(pair(v0 - x[m].v1, v1 - x[m].v2), b[m]); \
        ROWS_OF(j, m + 1) x[j] = MAC2(d, cb[j], cb[j], x[j]); \
        ROWS_OF(j, m) y[j] = MAC2(d, rb[j], rb[j], y[j]); \
        y[m] = MAC2(pair(ab[4 * m + 2], ab[4 * m + 3]), G[m], G[m], y[m]); \
        dn[2 * (i + m)] = d.v1; dn[2 * (i + m) + 1] = d.v2; \
        KEEP_D(ab[4 * m] = d.v1; ab[4 * m + 1] = d.v2;) \
        PENDING(int5 dc = {0, 2 * l, h, par, 0}; v_f32_st_tnsr(dc, P, d.v1); dc[1] += 1; v_f32_st_tnsr(dc, P, d.v2);) \
        vc[0] = 0; v_f32_st_tnsr(vc, o, y[m].v1 + 0.f); vc[0] = 64; v_f32_st_tnsr(vc, o, y[m].v2 + 0.f); }
#define LANES(m, g) ROWS_OF(j, m) { cb[j] = DG(cb[j], g); rb[j] = DG(rb[j], g); }
#define LANES0(g) LANES(0, g)
#define LANES1(g) LANES(1, g)
#define LANES2(g) LANES(2, g)
#define LANES3(g) LANES(3, g)
    ROW_ITSELF(0)
    if (R > 1) ROW_ITSELF(1)
    if (R > 2) { ROW_ITSELF(2) ROW_ITSELF(3) }
    return keep;
}

#ifdef WIDE
// A vector load does not wait for an older vector store to the same bytes. The pair below is to hold later loads back until all older
// stores can be read (TPC user guide, "TPC Coherency"; intrinsics guide, "Aso"). The simulator has no store queue and cannot show a missing
// one, and the card has read old bytes behind it. So only this build has it, which no engine runs.
static inline void visible(void) { aso(SW_INC | SW_VPU); aso(SW_DEC | SW_SPU); }

void main(tensor q, tensor k, tensor v, tensor eg, tensor beta, tensor from, tensor S, tensor o, int T)
#else
void main(tensor q, tensor k, tensor v, tensor eg, tensor beta, tensor cursor, tensor word,
          tensor S, tensor KP, tensor P, tensor o, int T)
#endif
{
    const int5 idx = get_index_space_offset();
#ifdef GDN_EVERY_CORE
    if (idx[0] >= GDN_HK) return;          // a box past the heads: the core only keeps up with the launches
#endif
    const int5 isz = get_index_space_size();
#ifdef WIDE
    const tensor KP = S, P = S;            // (nothing uses them)
    const int end = T, start = 0, front = CHUNK, behind = 0, slot = 0, next = 0;
#else
    const int5 z = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(z, cursor)), valid = (s_i32_ld_g(gen_addr(z, word)) >> 24) & 0x7F;
    const int end = valid > 0 && valid < T ? valid : T, slots = get_dim_size(S, 3) - 1;
    // the call's first `front` rows lie in one chunk, from its row `start`, and `behind` rows in the next one
    const int start = cur & (CHUNK - 1), front = s_i32_min(end, CHUNK - start), behind = end - front, slot = (cur >> 6) & slots, next = slot ^ slots;
#endif
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);
    for (int kh = idx[0]; kh < idx[0] + isz[0]; ++kh) {
#ifdef WIDE
        for (int c = 0; c < 256 * GDN_REP; ++c) {
            const int5 sc = {64 * (c & 1), (c >> 1) & 127, kh * GDN_REP + (c >> 8), 0, 0};
            v_f32_st_tnsr(sc, S, v_f32_ld_tnsr_b(sc, from));
        }
#pragma nounroll
        for (int at = 0; at < T; at += CHUNK) {
            visible();
#else
        {
            const int at = 0;
#endif
#pragma nounroll
            for (int h0 = kh * GDN_REP; h0 < (kh + 1) * GDN_REP; h0 += HEADS) {
                const bool last = h0 + HEADS == (kh + 1) * GDN_REP;
                float64 e = e_first();
                // The rows in front of the chunk's end, then the next state with those behind it: rows `from` .. from + n - 1 of a part. A
                // step has all rows behind the end in one pass, for all heads; a tile CARRY of them.
                int from = 0, n = front, on = 0, more = 1;
#pragma nounroll
                while (more) {
                    const int i0 = at + (on ? front : 0), t0 = on ? 0 : start, par = on ? next : slot;
                    __local__ float64 *cols = on ? KPV_ : KPV, *cr = on ? CR_(front, behind) : CR, *dn = on ? DN_(front) : DN;
                    int i;
                    if (from + n > 0) keep_k(k, KP, kh, par, i0, from + n, t0, cols, last && (!on || from + n == behind));
                    for (i = 0; i + 4 <= n; i += 4) inner<4>(q, k, kh, i0 + from + i, cols, cr + 2 * i);
                    PENDING(for (; i < n; ++i) inner<1>(q, k, kh, i0 + from + i, cols, cr + 2 * i);)
#ifndef TILE
                    if (!on) {
                        for (i = 0; i + 2 <= n; i += 2) state_sums<2, GDN_REP>(S, q, k, h0, par, i0 + i, AB + 4 * i);
                        if (i < n) state_sums<1, GDN_REP>(S, q, k, h0, par, i0 + i, AB + 4 * i);
                    }
#endif
#pragma nounroll
                    for (int h = h0; h < h0 + HEADS; ++h) {
                        __local__ float64* ab = on ? AB_(front, behind) : AB + 4 * HEAD_ROWS * (h - h0);
                        if (on) next_state(S, q, k, KP, P, h, slot, next, from + n == behind, LAST_E[h - h0], at, start, OWN(front, h - h0), i0 + from, n, ab);
                        if (from == 0) {
                            e = e_first();
                            PENDING(if (t0 > 0) { int5 ec = {0, 128 + t0 - 1, h, par, 0}; e = v_f32_ld_tnsr_b(ec, P); })
                        }
#ifdef TILE
#define SUMS(R) { if (!on) state_sums<R, 1>(S, q, k, h, par, i0 + i, AB); \
                  e = chunk_sums<R>(v, eg, beta, P, o, h, par, i0, t0, from + i, on ? ab + 4 * i : AB, cr + 2 * i, dn, e); }
#else
#define SUMS(R) e = chunk_sums<R>(v, eg, beta, P, o, h, par, i0, t0, i, ab + 4 * i, cr + 2 * i, dn, e);
#endif
                        for (i = 0; i + 4 <= n; i += 4) { SUMS(4) }
                        PENDING(for (; i < n; ++i) { SUMS(1) })
                        if (!on) LAST_E[h - h0] = e;
                    }
                    if (on) from += n;
                    more = on ? from < behind : start + front == CHUNK;
                    n = s_i32_min(behind - from, CARRY);
#ifndef TILE
                    if (more) {
                    // d of the rows in front, from AB to its place: closed up from the first one, then moved up from the last one
#pragma nounroll
                    for (int m = 0, to = 0; m < ROWS * GDN_REP; ++m) if ((m & (ROWS - 1)) < front) {
                        const float64 d1 = AB[4 * m], d2 = AB[4 * m + 1]; AB[to] = d1; AB[to + 1] = d2; to += 2;
                    }
#pragma nounroll
                    for (int m = 2 * GDN_REP * front - 1; m >= 0; --m) OWN(front, 0)[m] = AB[m];
                    }
#endif
                    on = 1;
                }
            }
        }
        PENDING(for (int i = end; i < T; ++i)
            for (int h = 0; h < 2 * GDN_REP; ++h) { const int5 oc = {64 * (h & 1), kh * GDN_REP + (h >> 1), i, 0, 0}; v_f32_st_tnsr(oc, o, 0.f); })
    }
}
