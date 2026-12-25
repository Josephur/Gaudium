// gdn_grid.h: the vector form of the one definition of the gated DeltaNet recurrence on Direct (kernels gdn_grid*).
//
// Positions are cut into chunks of 64, counted from position 0 of the K/V cache. t, u = position mod 64 in the row's chunk, S0 = the
// state before the chunk's first row. A chain is one fused multiply-add per term in the stated order, from +0, results below the
// normal range become 0. This is what the matrix engines form in FP32 type 0x0e, so either engine may compute a chain. ~ rounds to the
// grid below.
//
//   E[t][t] = 1, E[t][u] = E[t-1][u] g[t] (u < t)      G[0] = g[0], G[t] = G[t-1] g[t]                    per value head
//   A[t] = chain over c = 0..127 of k[t][c] S0[c]      B[t] = the same with q[t]
//   C[t][u] = chain over c of k[t][c] k[u][c]          R[t][u] = chain over c of q[t][c] k[u][c]          per key head
//   X[t] = chain over u = 0..t-1 of ~(E C)[t][u] d[u]  d[t] = ~((v[t] - fma(G[t], A[t], X[t])) beta[t])
//   Y[t] = chain over u = 0..t of ~(E R)[t][u] d[u]    o[t] = fma(G[t], B[t], Y[t]) + 0
//   after row 63: Z[c] = chain over u = 0..63 of ~(E[63][u] k[u][c]) d[u],   S0' = ~fma(G[63], S0, Z)
//
// A row reads S0 and the rows before it in its chunk, never how many rows a step holds: one row at a time, a drafted step and a
// prompt tile leave the same bits. Nothing is divided by E or G, so they may underflow to 0.
//
// The grid: ~(a b) = fma(a, b, c) - c and ~x = (x + c) - c with c = 3 x 2^-51 are multiples of 2^-74, and a 0 is +0. Every factor of a
// chain is one, k and q from their own kernel. The engines differ in one sum alone (measured): the matrix engines turn every exact result
// below 2^-126 into +0, the vector cores round one within 2^-150 of it up to 2^-126, and keep the sign of the others. On the grid an
// exact result is a multiple of 2^-149, so none lies there. Signs of zeros end at the next ~ or at o.
#ifndef GDN_GRID_H
#define GDN_GRID_H

#define CHUNK 64
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
// The group selectors must be literals at the call site (tpc-clang fails on inline function parameters).
#define DG(a, g) ({ const float64 a_ = (a); v_f32_mov_dual_group_all_b(a_, 0xFFFFFFFF, g, g, g, g, WRA, a_); })
#define MAC2(a, b, c, acc) v_f32_mac_x2_b((a), (b), (c), (acc), 0, 1, 0)

static inline float128 pair(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }
#define GRID 0x1.8p-50f
// ~(a b), and the same for two vectors a with one b
static inline float64 grid_product(float64 a, float64 b) { const float64 c = GRID; return v_f32_mac_b(a, b, c) - c; }
static inline float128 grid_products(float128 a, float64 b) {
    const float64 c = GRID;
    float128 r = MAC2(a, b, b, pair(c, c));
    r.v1 = r.v1 - c; r.v2 = r.v2 - c;
    return r;
}
static inline float64 on_grid(float64 x) { const float64 c = GRID; return (x + c) - c; }
// a shuffle that takes element e of each dual group into its every lane
static inline uchar256 pat_of(int e) { const unsigned char b = (unsigned char)((e & 7) | ((e >> 3) << 5) | 0x80); const uchar256 r = b; return r; }
// (Without its last argument the shuffle would need its result in the register of x, and a copy of x for the next one.)
#define ELEM(x, pat) ({ float64 any_; v_f32_shuffle_b((x), pat, 0, any_); })
// lane l of x in every lane
static inline float64 lane_of(float64 x, int l) {
    const uchar256 pat = pat_of(l & 15);
    x = ELEM(x, pat);
    const int g = l >> 4;
    if (g == 0) return DG(x, 0);
    if (g == 1) return DG(x, 1);
    if (g == 2) return DG(x, 2);
    return DG(x, 3);
}

// The row of E before a chunk's first row. A stored row t holds E[t][u] in lanes u < 63 and G[t] in lane 63.
static inline float64 e_first() { return v_f32_sel_eq_i32_b((int64)V_LANE_ID_32, CHUNK - 1, 1.f, 0.f); }
// Row t from the stored row t-1: x = E[t-1] g. Its lane 63 is G[t]; e_coef gives E[t][0..t], e_keep the row to store.
static inline float64 e_coef(float64 x, int t) { return v_f32_sel_eq_i32_b((int64)V_LANE_ID_32, t, 1.f, x); }
static inline float64 e_keep(float64 x, float64 coef, int t) { return t == CHUNK - 1 ? x : coef; }
#endif
