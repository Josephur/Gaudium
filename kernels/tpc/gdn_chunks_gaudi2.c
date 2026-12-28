// gdn_chunks: what the vector cores do of the recurrence of gdn_grid.h in a prompt tile of whole chunks, between the matrix engines'
// products. n chunks, T = 64 n rows. Matrices are {columns, rows, head, chunk}. kq has the k rows of a chunk, then its q rows: once per
// key head, and a copy per value head.
//
//   product     CR = kq kT: C, then R                               all chunks, per key head
//   gdn_coef    E and G; wc = ~(E C), wr = ~(E R), ek = ~(E[63] k)  all chunks
//   chunk by chunk:
//     product   AB = kq S: A, then B
//     gdn_rows  X and d, one row after the other
//     product   Z = ekT d
//     gdn_next  the state behind the chunk, ~(G[63] S + Z)
//               or gdn_last for the tile's last chunk, whose rows may end anywhere in the tile
//   product     Y = wr d                                            all chunks
//   gdn_out     o = G B + Y                                         all chunks
//
// Every product is a chain in the order gdn_grid.h states (FP32 type 0x0e). Rows u > t of wr are +0 and change no sum. wc[t][63] carries
// G[t]: X of row t reads the columns below t only.
#include "gdn_shape.h"
#include "gdn_grid.h"

__local__ float64 PATS[16];                // pat_of(0..15)
#define PAT(e) ((uchar256)PATS[e])
#define FOUR(M) M(0) M(1) M(2) M(3)
#if defined(COEF)
//  0 eg  1 beta {64, T} (lane = value head)   2 CR {64, 128, HK, n}   3 kq {128, 128, HK, n}
//  4 wc  5 wr {64, 64, HV, n}   6 ek {128, 64, HV, n}   7 bt {64, HV, n}: beta with a lane per row
// Index space {HK n}: a key head of a chunk. Scalar: HK.
__local__ float64 GV[GDN_REP][CHUNK];      // g of a head's rows, each in every lane
// g and beta of a head whose lane lies in dual group `grp`, a literal
#define GATES(grp) { _Pragma("unroll 4") for (int t = 0; t < CHUNK; ++t) { const int5 at = {0, 64 * j + t, 0, 0, 0}; \
        const float64 g = DG(v_f32_ld_tnsr_b(at, eg), grp), b = DG(v_f32_ld_tnsr_b(at, beta), grp); \
        GV[r][t] = ELEM(g, own); by_row = v_f32_sel_eq_i32_b(lane, t, ELEM(b, own), by_row); } }
// ek of the 16 rows of dual group `grp`
#define SCALED(grp) { const float64 e16 = DG(last, grp); _Pragma("unroll 4") for (int u = 0; u < 16; ++u) { \
        int5 in = {0, 16 * grp + u, kh, j, 0}, at = {0, 16 * grp + u, h, j, 0}; const float64 e = ELEM(e16, PAT(u)); \
        v_f32_st_tnsr(at, ek, grid_product(e, v_f32_ld_tnsr_b(in, kq))); in[0] = 64; at[0] = 64; v_f32_st_tnsr(at, ek, grid_product(e, v_f32_ld_tnsr_b(in, kq))); } }
void main(tensor eg, tensor beta, tensor CR, tensor kq, tensor wc, tensor wr, tensor ek, tensor bt, int heads) {
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int64 lane = (int64)V_LANE_ID_32;
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int j = i / heads, kh = i - j * heads;
        for (int r = 0; r < GDN_REP; ++r) {
            const int h = kh * GDN_REP + r;
            const uchar256 own = pat_of(h & 15);
            float64 by_row = 0.f;
            if (h < 16) GATES(0) else if (h < 32) GATES(1) else if (h < 48) GATES(2) else GATES(3)
            const int5 at = {0, h, j, 0, 0};
            v_f32_st_tnsr(at, bt, by_row);
        }
        float64 keep[GDN_REP];
#pragma unroll
        for (int r = 0; r < GDN_REP; ++r) keep[r] = e_first();
#pragma nounroll
        for (int t = 0; t < CHUNK; ++t) {
            const int5 of_c = {0, t, kh, j, 0}, of_r = {0, CHUNK + t, kh, j, 0};
            const float64 c = v_f32_ld_tnsr_b(of_c, CR), q = v_f32_ld_tnsr_b(of_r, CR);
#pragma unroll
            for (int r = 0; r < GDN_REP; ++r) {
                const int5 out = {0, t, kh * GDN_REP + r, j, 0};
                const float64 x = keep[r] * GV[r][t], e = e_coef(x, t);
                const float128 w = grid_products(pair(c, q), e);
                const float64 own = w.v2;
                v_f32_st_tnsr(out, wc, v_f32_sel_eq_i32_b(lane, CHUNK - 1, x, w.v1));
                v_f32_st_tnsr(out, wr, v_f32_sel_eq_i32_b(lane, CHUNK - 1, t == CHUNK - 1 ? own : (float64)0.f, own));
                keep[r] = e_keep(x, e, t);
            }
        }
        for (int r = 0; r < GDN_REP; ++r) {
            const int h = kh * GDN_REP + r;
            const float64 last = v_f32_sel_eq_i32_b(lane, CHUNK - 1, 1.f, keep[r]);
            FOUR(SCALED)
        }
    }
}
#elif defined(ROWS)
//  0 wc {64, 64, HV}   1 AB {128, 128, HV}   2 v {128, 64, HV}   3 bt {64, HV}   4 d {128, 64, HV}, all of one chunk
// Index space {HV / 2}: two heads side by side, so that one works while the other waits for its last row.
__local__ float64 D[2][2 * CHUNK];
#define BOTH(M, j) M(0, j) M(1, j)
#define ROWS4(M) BOTH(M, 0) BOTH(M, 1) BOTH(M, 2) BOTH(M, 3)
#define W(h_, j) w##h_##j
#define X(h_, j) x##h_##j
#define DNEW(h_, j) d##h_##j
#define DECLARE(h_, j) const int5 c##h_##j = {0, t + j, h + h_, 0, 0}; const float64 W(h_, j) = v_f32_ld_tnsr_b(c##h_##j, wc); float128 X(h_, j) = {0}; float128 DNEW(h_, j);
#define ADD(h_, j) { const float64 b = ELEM(g##h_##j, pat); X(h_, j) = MAC2(du##h_, b, b, X(h_, j)); }
#define PART(h_, j) const float64 g##h_##j = DG(W(h_, j), from);
// what the rows lo .. hi of dual group `from` add to four rows of both heads
#define OLDER(from_, hi) { enum { from = from_ }; ROWS4(PART) _Pragma("unroll 2") for (int u = 0; u < (hi); ++u) { const uchar256 pat = PAT(u); \
        const float128 du0 = pair(D[0][2 * (16 * from + u)], D[0][2 * (16 * from + u) + 1]), du1 = pair(D[1][2 * (16 * from + u)], D[1][2 * (16 * from + u) + 1]); \
        ROWS4(ADD) } }
#define OWNPART(h_, j) const float64 o##h_##j = DG(W(h_, j), grp);
// row m of the four adds to row j
#define BEHIND(h_, j, m) { const float64 b = ELEM(o##h_##j, p##m); X(h_, j) = MAC2(DNEW(h_, m), b, b, X(h_, j)); }
#define READ(h_, j) int5 at##h_##j = {0, t + j, h + h_, 0, 0}; const float64 a##h_##j = v_f32_ld_tnsr_b(at##h_##j, AB), v##h_##j = v_f32_ld_tnsr_b(at##h_##j, v); \
        at##h_##j[0] = 64; const float64 A##h_##j = v_f32_ld_tnsr_b(at##h_##j, AB), V##h_##j = v_f32_ld_tnsr_b(at##h_##j, v); \
        const float64 G##h_##j = ({ const float64 z_ = DG(W(h_, j), 3); ELEM(z_, PAT(15)); }), b##h_##j = ELEM(beta##h_, p##j);
#define FINISH(h_, j) { X(h_, j) = MAC2(pair(a##h_##j, A##h_##j), G##h_##j, G##h_##j, X(h_, j)); \
        DNEW(h_, j) = grid_products(pair(v##h_##j - X(h_, j).v1, V##h_##j - X(h_, j).v2), b##h_##j); }
#define STORE(h_, j) { D[h_][2 * (t + j)] = DNEW(h_, j).v1; D[h_][2 * (t + j) + 1] = DNEW(h_, j).v2; \
        v_f32_st_tnsr(at##h_##j, d, DNEW(h_, j).v2); at##h_##j[0] = 0; v_f32_st_tnsr(at##h_##j, d, DNEW(h_, j).v1); }
#define BEHIND2(j, m) BEHIND(0, j, m) BEHIND(1, j, m)
// the 16 rows of dual group `grp_`, four at a time: each row is its own chain, and the four take one another in order
#define GROUP(grp_, OLD) { enum { grp = grp_ }; const float64 beta0 = DG(all0, grp), beta1 = DG(all1, grp); \
    _Pragma("nounroll") for (int s = 0; s < 16; s += 4) { const int t = 16 * grp + s; \
        ROWS4(DECLARE) OLD if (s > 0) OLDER(grp_, s) \
        const uchar256 p0 = PAT(s), p1 = PAT(s + 1), p2 = PAT(s + 2), p3 = PAT(s + 3); (void)p3; \
        ROWS4(OWNPART) ROWS4(READ) \
        BOTH(FINISH, 0) BEHIND2(1, 0) BOTH(FINISH, 1) BEHIND2(2, 0) BEHIND2(2, 1) BOTH(FINISH, 2) BEHIND2(3, 0) BEHIND2(3, 1) BEHIND2(3, 2) BOTH(FINISH, 3) \
        ROWS4(STORE) } }
void main(tensor wc, tensor AB, tensor v, tensor bt, tensor d) {
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);
    for (int h = 2 * idx[0]; h < 2 * (idx[0] + isz[0]); h += 2) {
        const int5 b0c = {0, h, 0, 0, 0}, b1c = {0, h + 1, 0, 0, 0};
        const float64 all0 = v_f32_ld_tnsr_b(b0c, bt), all1 = v_f32_ld_tnsr_b(b1c, bt);
        GROUP(0, )
        GROUP(1, OLDER(0, 16))
        GROUP(2, OLDER(0, 16) OLDER(1, 16))
        GROUP(3, OLDER(0, 16) OLDER(1, 16) OLDER(2, 16))
    }
}
#elif defined(NEXT)
//  0 S {128, 128, HV}   1 wc {64, 64, HV}   2 Z {128, 128, HV}   3 S behind the chunk {128, 128, HV}
// Index space {4 HV}: 32 rows of a head.
void main(tensor S, tensor wc, tensor Z, tensor to) {
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int h = i >> 2, c0 = 32 * (i & 3);
        const int5 last = {0, CHUNK - 1, h, 0, 0};
        const float64 G = lane_of(v_f32_ld_tnsr_b(last, wc), CHUNK - 1);
#pragma unroll 32
        for (int c = c0; c < c0 + 32; ++c) {
            int5 at = {0, c, h, 0, 0};
            v_f32_st_tnsr(at, to, on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(at, S), v_f32_ld_tnsr_b(at, Z)))); at[0] = 64;
            v_f32_st_tnsr(at, to, on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(at, S), v_f32_ld_tnsr_b(at, Z))));
        }
    }
}
#elif defined(LAST_CHUNK)
//  0 S in front of the tile {128, 128, HV}   1 S behind its chunks but the last {128, 128, HV, n - 1}
//  2 wc {64, 64, HV}   3 Z {128, 128, HV}, both of the last chunk
//  4 k {128, 64, HK, n}   5 d {128, 64, HV, n}   6 eg {64, T}   7 {2}: [1]: how many rows are the prompt's, or 0: all
//  8 S behind the tile {128, 128, HV}   9 KP {64, 256, HK, 2}   10 P {64, 192, HV, 2}: the pending rows of gdn_grid
// Index space {4 HV}: 32 rows of a head's state, and a quarter of its pending rows. Scalars: n, value heads per key head.
// Of a full tile this is gdn_next of its last chunk. Where the prompt ends in chunk c, 8 gets the state in front of c, as c's own rows
// need it, and those rows go where gdn_grid looks for them. What lies behind the end there are the zeros of the prep and what follows
// from them: gdn_grid reads no row before it has written it.
__local__ float64 KPV[64];
void main(tensor S, tensor between, tensor wc, tensor Z, tensor k, tensor d, tensor eg, tensor slot, tensor to, tensor KP, tensor P, int n, int rep) {
    const int5 idx = get_index_space_offset(), isz = get_index_space_size(), one = {1, 0, 0, 0, 0};
    const int valid = s_i32_ld_g(gen_addr(one, slot));
    const int full = valid <= 0 || valid >= CHUNK * n, chunk = full ? n - 1 : valid >> 6;
    const int pending = !full && (valid & (CHUNK - 1)) != 0, par = chunk & 1;
    // Keep each state transfer in a separate loop so all 32 rows can overlap.
#define STATE(from_, set, value) _Pragma("unroll 32") for (int c = 32 * part; c < 32 * part + 32; ++c) { int5 at = {0, c, h, 0, 0}, of = {0, c, h, set, 0}; \
            { const float64 x = v_f32_ld_tnsr_b(of, from_); v_f32_st_tnsr(at, to, value); } at[0] = 64; of[0] = 64; \
            { const float64 x = v_f32_ld_tnsr_b(of, from_); v_f32_st_tnsr(at, to, value); } }
    // At an internal chunk boundary there are no pending rows to transpose.
    if (!full && !pending) {
        for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
            const int h = i >> 2, part = i & 3;
            STATE(between, chunk - 1, x)
        }
        return;
    }
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int h = i >> 2, part = i & 3;
        if (full) {
            const int5 last = {0, CHUNK - 1, h, 0, 0};
            const float64 G = lane_of(v_f32_ld_tnsr_b(last, wc), CHUNK - 1);
            STATE(between, chunk - 1, on_grid(v_f32_mac_b(G, x, v_f32_ld_tnsr_b(at, Z))))
        } else if (chunk > 0) { STATE(between, chunk - 1, x) }
        else { STATE(S, 0, x) }
        if (!pending) continue;
        if (part < 2) {
            const int kh = h / rep;
            // half the channels of k, by columns and by rows
            if (h != kh * rep) continue;
            // rows t, 16 + t, 32 + t and 48 + t trade their dual groups, then each group turns its 16 x 16 numbers
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
#define ROW(m) int5 of##m = {64 * part, 16 * m + t, kh, chunk, 0}, row##m = {0, 2 * CHUNK + 2 * (16 * m + t) + part, kh, par, 0}; \
                const float64 x##m = v_f32_ld_tnsr_b(of##m, k); v_f32_st_tnsr(row##m, KP, x##m);
#define PLACE(x, g, a, b, c, d, y) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFF, g, g, g, g, MkWrA(a, b, c, d), y)
#define TRADE(g) { float64 y = PLACE(x0, g, 3, 0, 0, 0, x0); y = PLACE(x1, g, 0, 3, 0, 0, y); y = PLACE(x2, g, 0, 0, 3, 0, y); KPV[16 * g + t] = PLACE(x3, g, 0, 0, 0, 3, y); }
                FOUR(ROW) FOUR(TRADE)
            }
            // Transpose each 16x16 dual group by exchanging the four row and lane bits.
            const uchar256 lane = (read_lane_id_1b_b() >> 2) & 15;
            const int64 id = (int64)V_LANE_ID_32;
#pragma nounroll
            for (int base = 0; base < 64; base += 16) {
                float64 rows[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) rows[i] = KPV[base + i];
#define SWAP_BIT(bit) { \
                const uchar256 src = lane ^ (unsigned char)bit; \
                const uchar256 pat = ((src & 7) | ((src >> 3) << 5)) | 0x80; \
                const int64 hi = id & bit; \
                _Pragma("unroll") for (int i = 0; i < 16; ++i) if (!(i & bit)) { \
                    const float64 x = rows[i], y = rows[i + bit]; \
                    rows[i] = v_f32_sel_eq_i32_b(hi, 0, x, v_f32_shuffle_b(y, pat, 0, y)); \
                    rows[i + bit] = v_f32_sel_eq_i32_b(hi, 0, v_f32_shuffle_b(x, pat, 0, x), y); \
                } }
                SWAP_BIT(1) SWAP_BIT(2) SWAP_BIT(4) SWAP_BIT(8)
#undef SWAP_BIT
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int5 col = {0, 64 * part + base + i, kh, par, 0};
                    v_f32_st_tnsr(col, KP, rows[i]);
                }
            }
        } else if (part == 2) {
#pragma unroll 8
            for (int t = 0; t < 2 * CHUNK; ++t) {
                const int5 from = {64 * (t & 1), t >> 1, h, chunk, 0}, row = {0, t, h, par, 0};
                v_f32_st_tnsr(row, P, v_f32_ld_tnsr_b(from, d));
            }
        } else {
            float64 keep = e_first();
#pragma unroll 4
            for (int t = 0; t < CHUNK; ++t) {
                const int5 of_g = {0, CHUNK * chunk + t, 0, 0, 0}, row = {0, 2 * CHUNK + t, h, par, 0};
                const float64 x = keep * lane_of(v_f32_ld_tnsr_b(of_g, eg), h);
                keep = e_keep(x, e_coef(x, t), t);
                v_f32_st_tnsr(row, P, keep);
            }
        }
    }
}
#elif defined(OUT)
//  0 wc {64, 64, HV, n}   1 AB {128, 128, HV, n}   2 Y {128, 64, HV, n}   3 o {128, HV, T}
// Index space {HV n}: a head of a chunk. Scalar: HV.
void main(tensor wc, tensor AB, tensor Y, tensor o, int heads) {
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int j = i / heads, h = i - j * heads;
#pragma unroll 32
        for (int t = 0; t < CHUNK; ++t) {
            int5 at = {0, t, h, j, 0}, of_b = {0, CHUNK + t, h, j, 0}, to = {0, h, 64 * j + t, 0, 0};
            const float64 G = lane_of(v_f32_ld_tnsr_b(at, wc), CHUNK - 1);
            v_f32_st_tnsr(to, o, v_f32_mac_b(G, v_f32_ld_tnsr_b(of_b, AB), v_f32_ld_tnsr_b(at, Y)) + 0.f); at[0] = 64; of_b[0] = 64; to[0] = 64;
            v_f32_st_tnsr(to, o, v_f32_mac_b(G, v_f32_ld_tnsr_b(of_b, AB), v_f32_ld_tnsr_b(at, Y)) + 0.f);
        }
    }
}
#endif
