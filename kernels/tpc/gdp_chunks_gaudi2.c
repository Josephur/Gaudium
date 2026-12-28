// gdp_chunks_gaudi2.c: TPC kernels between MME DenseF32Batch::strict() products for wide GDP prompt tiles.
// Exact bit-for-bit match to gdp_grid_gaudi2.c on chunks of 16 tokens (48 Householder sub-steps, DK=128, DV=64, HK=HV=H).
//
// Pipeline for a tile of T = 16 * n tokens (n chunks):
//   MME 1: CR = kq @ kq^T         [64, 128] x [64, 128]^T -> [64, 64]   count = H * n   (0..47: C, 48..63: R)
//   TPC 1: gdp_coef (-DCOEF)      builds wc {64, 48, H, n}, wr {64, 64, H, n}, ek {128, 64, H, n}, bt {64, H, n}
//   For chunk j = 0..n-1:
//     MME 2: AB = kq[j] @ S_j     [64, 128] x [128, 64] -> [64, 64]     count = H       (0..47: A, 48..63: B)
//     TPC 2: gdp_rows (-DROWS)    sequential u = 0..47 -> d {64, 64, H} (48..63 = +0.0f)
//     MME 3: Z  = ek[j]^T @ d[j]  [128, 64] x [64, 64]  -> [128, 64]    count = H
//     TPC 3: gdp_next (-DNEXT)    S_{j+1} = ~fma(G[15], S_j, Z)         (or gdp_last (-DLAST_CHUNK) on last chunk)
//   MME 4: Y  = wr @ d            [64, 64]  x [64, 64]  -> [64, 64]     count = H * n   (rows 0..15 active)
//   TPC 4: gdp_out  (-DOUT)       o[h, 16*j+t] = fma(G[t], B[t], Y[t]) + 0.0f

#include "gdn_grid.h"

#define GDP_TOK 16
#define GDP_SUB 48

__local__ float64 PATS[16];
#define PAT(e) ((uchar256)PATS[e])
#define BY_GROUP(group, M) { const int g_ = (group); if (g_ < 2) { if (g_ == 0) { M(0) } else { M(1) } } else { if (g_ == 2) { M(2) } else { M(3) } } }

// to[c] = ~fma(G, SRC[c], ZT[c]) for 32 rows c, 4 rows a turn. A row takes more cycles than a turn has, so a turn does one part of
// three sets of rows: it loads the rows of the next turn, multiplies and adds the grid constant for its own, and takes the constant
// off and stores for the turn before. SRC is read at ao, ZT at AZ (STEPZ steps it when it is not ao), to is written at as.
#define STATE_LOAD4 \
    s0 = v_f32_ld_tnsr_b(ao, SRC); z0 = v_f32_ld_tnsr_b(AZ, ZT); ao[1] += 1; STEPZ \
    s1 = v_f32_ld_tnsr_b(ao, SRC); z1 = v_f32_ld_tnsr_b(AZ, ZT); ao[1] += 1; STEPZ \
    s2 = v_f32_ld_tnsr_b(ao, SRC); z2 = v_f32_ld_tnsr_b(AZ, ZT); ao[1] += 1; STEPZ \
    s3 = v_f32_ld_tnsr_b(ao, SRC); z3 = v_f32_ld_tnsr_b(AZ, ZT); ao[1] += 1; STEPZ
#define STATE_STORE4(q0_, q1_, q2_, q3_) \
    v_f32_st_tnsr(as, to, q0_); as[1] += 1; v_f32_st_tnsr(as, to, q1_); as[1] += 1; \
    v_f32_st_tnsr(as, to, q2_); as[1] += 1; v_f32_st_tnsr(as, to, q3_); as[1] += 1;
#define STATE32 { \
    float64 s0, s1, s2, s3, z0, z1, z2, z3, r0, r1, r2, r3; \
    STATE_LOAD4 \
    { \
        const float64 m0 = v_f32_mac_b(G, s0, z0), m1 = v_f32_mac_b(G, s1, z1); \
        const float64 m2 = v_f32_mac_b(G, s2, z2), m3 = v_f32_mac_b(G, s3, z3); \
        STATE_LOAD4 \
        r0 = m0 + grid; r1 = m1 + grid; r2 = m2 + grid; r3 = m3 + grid; \
    } \
    _Pragma("nounroll") for (int k_ = 0; k_ < 6; ++k_) { \
        const float64 m0 = v_f32_mac_b(G, s0, z0), m1 = v_f32_mac_b(G, s1, z1); \
        const float64 m2 = v_f32_mac_b(G, s2, z2), m3 = v_f32_mac_b(G, s3, z3); \
        const float64 q0 = r0 - grid, q1 = r1 - grid, q2 = r2 - grid, q3 = r3 - grid; \
        STATE_LOAD4 \
        r0 = m0 + grid; r1 = m1 + grid; r2 = m2 + grid; r3 = m3 + grid; \
        STATE_STORE4(q0, q1, q2, q3) \
    } \
    { \
        const float64 m0 = v_f32_mac_b(G, s0, z0), m1 = v_f32_mac_b(G, s1, z1); \
        const float64 m2 = v_f32_mac_b(G, s2, z2), m3 = v_f32_mac_b(G, s3, z3); \
        const float64 q0 = r0 - grid, q1 = r1 - grid, q2 = r2 - grid, q3 = r3 - grid; \
        STATE_STORE4(q0, q1, q2, q3) \
        r0 = m0 + grid; r1 = m1 + grid; r2 = m2 + grid; r3 = m3 + grid; \
        const float64 u0 = r0 - grid, u1 = r1 - grid, u2 = r2 - grid, u3 = r3 - grid; \
        STATE_STORE4(u0, u1, u2, u3) \
    } }

#if defined(COEF)
// in0 eg {64, 16*n}, in1 beta {64, 3, 16*n}, in2 CR {64, 64, H, n}, in3 kq {128, 64, H, n}
// out0 wc {64, 48, H, n}, out1 wr {64, 64, H, n}, out2 ek {128, 64, H, n}, out3 bt {64, H, n}
// Scalar: H. Index space: {H * n}.
//
// Per head and chunk: (1) the head's lane of the 16 eg rows and 48 beta rows is gathered into lanes t of four vectors, (2) the row of E
// runs token by token, each token's four products as two double multiply-adds, (3) ek the same way, row by row.
// (2) and (3) are straight code with constant coordinates, written in the order it should run: the compiler gives a value the
// register of the value that ended before it in the source, so work that is to overlap must overlap there.
static inline float128 grid_pair(float128 a, float64 b) {
    return v_f32_sub_x2_b(v_f32_madd_x2_vvsv_b(a, b, GRID, b), GRID, GRID);
}

void main(tensor eg, tensor beta, tensor CR, tensor kq,
          tensor wc, tensor wr, tensor ek, tensor bt, int H)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int64 lane = (int64)V_LANE_ID_32;
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);
    const int64 lane16 = lane & 15;
    const int64 third = (lane * 171) >> 9;          // lane / 3
    const int64 rem3 = lane - third * 3;
    // lane u takes element u / 3 of its dual group: one shuffle per half of the group (elements 0..7, 8..15)
    int64 q0 = (third & 7) | 0x80; q0 = q0 | (q0 << 8); q0 = q0 | (q0 << 16);
    int64 q1 = (third & 7) | 0xA0; q1 = q1 | (q1 << 8); q1 = q1 | (q1 << 16);
    const uchar256 low8 = *(const uchar256*)&q0, high8 = *(const uchar256*)&q1;
    const float64 z = 0.f;

    int j = idx[0] / H, h = idx[0] - j * H;
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const uchar256 hpat = pat_of(h & 15);
        // lanes t (of the head's dual group) = the head's eg, beta of token t
        float64 egt = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f;
        {
            int5 ie = {0, GDP_TOK * j, 0, 0, 0}, i0 = {0, 0, GDP_TOK * j, 0, 0}, i1 = {0, 1, GDP_TOK * j, 0, 0}, i2 = {0, 2, GDP_TOK * j, 0, 0};
            // The rows nothing fills (wr 16..63, ek 48..63) are stored as +0 here, where the store slot is idle.
            int5 zw = {0, 16, h, j, 0}, z0 = {0, 48, h, j, 0}, z1 = {64, 48, h, j, 0};
#pragma unroll 4
            for (int t = 0; t < GDP_TOK; ++t) {
                const float64 x = v_f32_ld_tnsr_b(ie, eg);
                const float64 y0 = v_f32_ld_tnsr_b(i0, beta);
                const float64 y1 = v_f32_ld_tnsr_b(i1, beta);
                const float64 y2 = v_f32_ld_tnsr_b(i2, beta);
                ie[1] += 1; i0[2] += 1; i1[2] += 1; i2[2] += 1;
                egt = v_f32_sel_eq_i32_b(lane16, t, ELEM(x, hpat), egt);
                b0 = v_f32_sel_eq_i32_b(lane16, t, ELEM(y0, hpat), b0);
                b1 = v_f32_sel_eq_i32_b(lane16, t, ELEM(y1, hpat), b1);
                b2 = v_f32_sel_eq_i32_b(lane16, t, ELEM(y2, hpat), b2);
                v_f32_st_tnsr(zw, wr, z); zw[1] += 1; v_f32_st_tnsr(zw, wr, z); zw[1] += 1; v_f32_st_tnsr(zw, wr, z); zw[1] += 1;
                v_f32_st_tnsr(z0, ek, z); z0[1] += 1; v_f32_st_tnsr(z1, ek, z); z1[1] += 1;
            }
        }
#define G4(dg_) { egt = DG(egt, dg_); b0 = DG(b0, dg_); b1 = DG(b1, dg_); b2 = DG(b2, dg_); }
        BY_GROUP(h >> 4, G4)
#undef G4
        // bt: lane 3 t + m = beta m of token t, lanes 48..63 = +0
        {
#define THIRDS(b_) v_f32_sel_less_i32_b(lane, 24, ELEM(b_, low8), ELEM(b_, high8))
            float64 by_sub = v_f32_sel_eq_i32_b(rem3, 1, THIRDS(b1), THIRDS(b2));
            by_sub = v_f32_sel_eq_i32_b(rem3, 0, THIRDS(b0), by_sub);
#undef THIRDS
            v_f32_st_tnsr((int5){0, h, j, 0, 0}, bt, v_f32_sel_less_i32_b(lane, 48, by_sub, z));
        }

        // e = row t of E: the row before times eg[t], 1 in the token's own lanes. Lane 63 is G[t].
        // wc[3 t + m]: lanes < 3 t + m hold ~(C * e), lane 63 holds G[t], rest 0. wr[t]: lanes <= 3 t + 2 hold ~(R * e), rest 0.
        // A turn stores the rows of the token two before, starts its own products, steps E and reads the next token's rows, then
        // finishes its own.
        float64 e = e_first() * ELEM(egt, PAT(0));
        e = v_f32_mov_vb(1.f, 0, e, v_i32_cmp_eq_b(third, 0), 0);
        {
            int5 cl = {0, 0, h, j, 0}, sw = {0, 0, h, j, 0};
            float64 c0, c1, c2, cr, r0a, r1a, r2a, r3a, r0b, r1b, r2b, r3b, nx;
            float128 m01, m2r;
#define READ(t_) \
                cl[1] = 3 * (t_) + 0; c0 = v_f32_ld_tnsr_b(cl, CR); cl[1] = 3 * (t_) + 1; c1 = v_f32_ld_tnsr_b(cl, CR); \
                cl[1] = 3 * (t_) + 2; c2 = v_f32_ld_tnsr_b(cl, CR); cl[1] = 48 + (t_); cr = v_f32_ld_tnsr_b(cl, CR);
#define NEXT(t_) nx = ELEM(egt, PAT(t_));
#define START(t_) const float64 base##t_ = v_f32_sel_eq_i32_b(lane, 63, e, z); \
                m01 = v_f32_madd_x2_vvsv_b(pair(c0, c1), e, GRID, e); m2r = v_f32_madd_x2_vvsv_b(pair(c2, cr), e, GRID, e);
#define STEP(t_) e = e * nx; e = v_f32_mov_vb(1.f, 0, e, v_i32_cmp_eq_b(third, (t_)), 0);
#define FINISH(t_, s_) m01 = v_f32_sub_x2_b(m01, GRID, GRID); m2r = v_f32_sub_x2_b(m2r, GRID, GRID); \
                r0##s_ = v_f32_sel_less_i32_b(lane, 3 * (t_) + 0, m01.v1, base##t_); r1##s_ = v_f32_sel_less_i32_b(lane, 3 * (t_) + 1, m01.v2, base##t_); \
                r2##s_ = v_f32_sel_less_i32_b(lane, 3 * (t_) + 2, m2r.v1, base##t_); r3##s_ = v_f32_sel_less_i32_b(lane, 3 * (t_) + 3, m2r.v2, z);
#define STORE(t_, s_) \
                sw[1] = 3 * (t_) + 0; v_f32_st_tnsr(sw, wc, r0##s_); sw[1] = 3 * (t_) + 1; v_f32_st_tnsr(sw, wc, r1##s_); \
                sw[1] = 3 * (t_) + 2; v_f32_st_tnsr(sw, wc, r2##s_); sw[1] = (t_); v_f32_st_tnsr(sw, wr, r3##s_);
#define TURN(t_, n_, s_) NEXT(n_) STORE(t_ - 2, s_) START(t_) STEP(n_) READ(n_) FINISH(t_, s_)
            READ(0) NEXT(1) START(0) STEP(1) READ(1) FINISH(0, a)
            NEXT(2) START(1) STEP(2) READ(2) FINISH(1, b)
            TURN(2, 3, a) TURN(3, 4, b) TURN(4, 5, a) TURN(5, 6, b) TURN(6, 7, a) TURN(7, 8, b) TURN(8, 9, a)
            TURN(9, 10, b) TURN(10, 11, a) TURN(11, 12, b) TURN(12, 13, a) TURN(13, 14, b) TURN(14, 15, a)
            STORE(13, b) START(15) FINISH(15, b) STORE(14, a) STORE(15, b)
#undef READ
#undef NEXT
#undef START
#undef STEP
#undef FINISH
#undef STORE
#undef TURN
        }

        // ek[0..47] = ~(e[u] * k[u]) with the last row of E. Straight code again: a row is stored 6 rows after it was read.
        {
            const float64 e0 = DG(e, 0), e1 = DG(e, 1), e2 = DG(e, 2);
            int5 ka = {0, 0, h, j, 0}, kb = {64, 0, h, j, 0}, ea = {0, 0, h, j, 0}, eb = {64, 0, h, j, 0};
            float128 p0, p1, p2, p3, p4, p5, p6, p7;
#define PUT(r_, o_) ea[1] = (r_); v_f32_st_tnsr(ea, ek, p##o_.v1); eb[1] = (r_); v_f32_st_tnsr(eb, ek, p##o_.v2);
#define ROW(g_, q_, n_, o_) { enum { r = 16 * g_ + q_ }; if (r >= 6) { PUT(r - 6, o_) } \
                ka[1] = r; kb[1] = r; \
                const float128 k = pair(v_f32_ld_tnsr_b(ka, kq), v_f32_ld_tnsr_b(kb, kq)); \
                const float64 u = ELEM(e##g_, PAT(q_)); \
                p##n_ = v_f32_madd_x2_vvsv_b(k, u, GRID, u); p##n_ = v_f32_sub_x2_b(p##n_, GRID, GRID); }
#define ROWS16(g_) ROW(g_, 0, 0, 2) ROW(g_, 1, 1, 3) ROW(g_, 2, 2, 4) ROW(g_, 3, 3, 5) ROW(g_, 4, 4, 6) ROW(g_, 5, 5, 7) \
                ROW(g_, 6, 6, 0) ROW(g_, 7, 7, 1) ROW(g_, 8, 0, 2) ROW(g_, 9, 1, 3) ROW(g_, 10, 2, 4) ROW(g_, 11, 3, 5) \
                ROW(g_, 12, 4, 6) ROW(g_, 13, 5, 7) ROW(g_, 14, 6, 0) ROW(g_, 15, 7, 1)
            ROWS16(0) ROWS16(1) ROWS16(2)
            PUT(42, 2) PUT(43, 3) PUT(44, 4) PUT(45, 5) PUT(46, 6) PUT(47, 7)
#undef PUT
#undef ROW
#undef ROWS16
        }
        if (++h == H) { h = 0; ++j; }
    }
}

#elif defined(ROWS)
// in0 wc {64, 48, H}, in1 AB {64, 64, H}, in2 v {64, 64, H}, in3 bt {64, H}
// out0 d {64, 64, H} (rows 0..47 = d, rows 48..63 = +0.0f)
// Index space: {H} (1 head per point -> 24/24 TPCs on Nano, <= 2 heads/TPC on Flash).
//
// 4 rows at a time. X of rows t..t+3 is two double registers, and every earlier sub-step u adds its term to all four with two double
// multiply-adds (the stream). The four rows themselves are a chain, each waiting for the row before it, which leaves most of its
// cycles without a vector operation: the stream of the next four rows starts in those cycles.
//
// The stream takes two sub-steps a turn and runs one turn ahead: a turn adds the terms whose coefficients the turn before spread over
// the lanes, and spreads the next turn's. It reads d[u] and the shuffle patterns through the load intrinsic with a walking address,
// which keeps those loads one turn ahead too.
__local__ float64 D[GDP_SUB];
__local__ float64 PATX[18];             // PATX[e] takes element e & 15 of each dual group
__local__ float64 GV[4];                // G of the four rows of the stream
#define AT(arr_, i_) ((unsigned)&arr_[0] + 256u * (unsigned)(i_))
#define LOC(addr_) v_f32_ld_l_v_b(addr_)
#define LOCP(addr_) ((uchar256)v_f32_ld_l_v_b(addr_))

// A turn in four parts: a double multiply-add, and the coefficients of the sub-step two behind into the register it has just read.
#define T_A X01 = MAC2(ca01, da, da, X01); ca01.v1 = ELEM(g0, pa); ca01.v2 = ELEM(g1, pa);
#define T_B0 X23 = MAC2(ca23, da, da, X23); ca23.v1 = ELEM(g2, pa); ca23.v2 = ELEM(g3, pa); pa = LOCP(pp);
#define T_B X23 = MAC2(ca23, da, da, X23); ca23.v1 = ELEM(g2, pa); ca23.v2 = ELEM(g3, pa); da = LOC(dp); pa = LOCP(pp);
#define T_C X01 = MAC2(cb01, db, db, X01); cb01.v1 = ELEM(g0, pb); cb01.v2 = ELEM(g1, pb);
#define T_D0 X23 = MAC2(cb23, db, db, X23); cb23.v1 = ELEM(g2, pb); cb23.v2 = ELEM(g3, pb); pb = LOCP(pp + 256); pp += 512;
#define T_D X23 = MAC2(cb23, db, db, X23); cb23.v1 = ELEM(g2, pb); cb23.v2 = ELEM(g3, pb); \
    db = LOC(dp + 256); pb = LOCP(pp + 256); dp += 512; pp += 512;
#define TURN { T_A T_B T_C T_D }
// Turn q of a stream with every address written out: it adds sub-steps 2q and 2q + 1 and spreads 2q + 2 and 2q + 3. Eight
// sub-steps of the first sixteen and the next sixteen are runs of such turns in one piece, with no loop around them.
#define TURN_AT(q_) { \
    X01 = MAC2(ca01, da, da, X01); ca01.v1 = ELEM(g0, pa); ca01.v2 = ELEM(g1, pa); \
    X23 = MAC2(ca23, da, da, X23); ca23.v1 = ELEM(g2, pa); ca23.v2 = ELEM(g3, pa); \
    da = LOC(AT(D, 2 * (q_) + 2)); pa = LOCP(AT(PATX, (2 * (q_) + 4) & 15)); \
    X01 = MAC2(cb01, db, db, X01); cb01.v1 = ELEM(g0, pb); cb01.v2 = ELEM(g1, pb); \
    X23 = MAC2(cb23, db, db, X23); cb23.v1 = ELEM(g2, pb); cb23.v2 = ELEM(g3, pb); \
    db = LOC(AT(D, 2 * (q_) + 3)); pb = LOCP(AT(PATX, (2 * (q_) + 5) & 15)); }
// the last two sub-steps of a stream
#define FINAL { X01 = MAC2(ca01, da, da, X01); X23 = MAC2(ca23, da, da, X23); \
    X01 = MAC2(cb01, db, db, X01); X23 = MAC2(cb23, db, db, X23); }

// The start of the stream of rows tn..tn+3, in parts.
#define S_LOAD(tn) iw[1] = (tn); w0 = v_f32_ld_tnsr_b(iw, wc); iw[1] = (tn) + 1; w1 = v_f32_ld_tnsr_b(iw, wc); \
    iw[1] = (tn) + 2; w2 = v_f32_ld_tnsr_b(iw, wc); iw[1] = (tn) + 3; w3 = v_f32_ld_tnsr_b(iw, wc);
#define S_G g0 = DG(w0, 0); g1 = DG(w1, 0); g2 = DG(w2, 0); g3 = DG(w3, 0);
#define S_A { const uchar256 q_ = LOCP(AT(PATX, 0)); \
    ca01.v1 = ELEM(g0, q_); ca01.v2 = ELEM(g1, q_); ca23.v1 = ELEM(g2, q_); ca23.v2 = ELEM(g3, q_); }
#define S_B { const uchar256 q_ = LOCP(AT(PATX, 1)); \
    cb01.v1 = ELEM(g0, q_); cb01.v2 = ELEM(g1, q_); cb23.v1 = ELEM(g2, q_); cb23.v2 = ELEM(g3, q_); }
#define S_REST0 pa = LOCP(AT(PATX, 2)); pb = LOCP(AT(PATX, 3)); pp = AT(PATX, 4); X01 = pair(zero, zero); X23 = pair(zero, zero);
#define S_REST da = LOC(AT(D, 0)); db = LOC(AT(D, 1)); pa = LOCP(AT(PATX, 2)); pb = LOCP(AT(PATX, 3)); \
    dp = AT(D, 2); pp = AT(PATX, 4); X01 = pair(zero, zero); X23 = pair(zero, zero);
// G[t] is lane 63 of a row
#define S_GV(j) { const float64 t_ = DG(w##j, 3); GV[j] = ELEM(t_, p15); }

// The four rows t..t+3: x = fma(G, a, X), d = ~((v - x) beta), and d's term in the rows behind it. F(k) is what runs beside step k.
#define CHAIN(F) { \
    const float128 Y01 = X01; float128 Y23 = X23; const float64 h1 = g1, h2 = g2, h3 = g3; \
    const unsigned ps = AT(PATX, s); \
    ia[1] = t; const float64 G0 = GV[0], a0 = v_f32_ld_tnsr_b(ia, AB), v0 = v_f32_ld_tnsr_b(ia, v); const uchar256 p0 = LOCP(ps); \
    F(0) \
    float64 x = v_f32_madd_b(G0, a0, Y01.v1); \
    const float64 b0 = ELEM(beta_g, p0), c10 = ELEM(h1, p0); const float128 c230 = pair(ELEM(h2, p0), ELEM(h3, p0)); \
    ia[1] = t + 1; const float64 G1 = GV[1], a1 = v_f32_ld_tnsr_b(ia, AB), v1 = v_f32_ld_tnsr_b(ia, v); \
    const uchar256 p1 = LOCP(ps + 256); \
    F(1) \
    x = v0 - x; \
    F(2) \
    x = v_f32_madd_b(x, b0, grid); \
    F(3) \
    const float64 d0 = x - grid; \
    F(4) \
    float64 y = v_f32_madd_b(d0, c10, Y01.v2); Y23 = MAC2(c230, d0, d0, Y23); \
    F(5) \
    y = v_f32_madd_b(G1, a1, y); \
    const float64 b1 = ELEM(beta_g, p1); const float128 c231 = pair(ELEM(h2, p1), ELEM(h3, p1)); \
    ia[1] = t + 2; const float64 G2 = GV[2], a2 = v_f32_ld_tnsr_b(ia, AB), v2 = v_f32_ld_tnsr_b(ia, v); \
    const uchar256 p2 = LOCP(ps + 512); \
    F(6) \
    y = v1 - y; \
    F(7) \
    y = v_f32_madd_b(y, b1, grid); \
    F(8) \
    const float64 d1 = y - grid; \
    F(9) \
    Y23 = MAC2(c231, d1, d1, Y23); \
    F(10) \
    x = v_f32_madd_b(G2, a2, Y23.v1); \
    const float64 b2 = ELEM(beta_g, p2), c32 = ELEM(h3, p2); \
    ia[1] = t + 3; const float64 G3 = GV[3], a3 = v_f32_ld_tnsr_b(ia, AB), v3 = v_f32_ld_tnsr_b(ia, v); \
    const uchar256 p3 = LOCP(ps + 768); \
    F(11) \
    x = v2 - x; \
    F(12) \
    x = v_f32_madd_b(x, b2, grid); \
    F(13) \
    const float64 d2 = x - grid; \
    F(14) \
    y = v_f32_madd_b(d2, c32, Y23.v2); \
    F(15) \
    y = v_f32_madd_b(G3, a3, y); \
    const float64 b3 = ELEM(beta_g, p3); \
    F(16) \
    y = v3 - y; \
    F(17) \
    y = v_f32_madd_b(y, b3, grid); \
    F(18) \
    const float64 d3 = y - grid; \
    F(19) \
    D[t] = d0; D[t + 1] = d1; D[t + 2] = d2; D[t + 3] = d3; \
    is[1] = t; v_f32_st_tnsr(is, d, d0); is[1] = t + 1; v_f32_st_tnsr(is, d, d1); \
    is[1] = t + 2; v_f32_st_tnsr(is, d, d2); is[1] = t + 3; v_f32_st_tnsr(is, d, d3); KEEP }
// Beside rows 0..3: the start of the stream of rows 4..7. All its sub-steps are these rows.
#define BESIDE0(k) BESIDE0_##k
#define BESIDE0_0 S_LOAD(4)
#define BESIDE0_1 S_REST0
#define BESIDE0_2 S_G
#define BESIDE0_3 S_A
#define BESIDE0_4 S_B
#define BESIDE0_5
#define BESIDE0_6
#define BESIDE0_7
#define BESIDE0_8 S_GV(0)
#define BESIDE0_9
#define BESIDE0_10
#define BESIDE0_11
#define BESIDE0_12
#define BESIDE0_13 S_GV(1)
#define BESIDE0_14
#define BESIDE0_15
#define BESIDE0_16
#define BESIDE0_17 S_GV(2)
#define BESIDE0_18 S_GV(3)
#define BESIDE0_19
// Beside rows 4..7: the start of the stream of rows 8..11 and two turns, the second without sub-steps 4 and 5.
#define BESIDE1(k) BESIDE1_##k
#define BESIDE1_0 S_LOAD(8)
#define BESIDE1_1 S_REST
#define BESIDE1_2 S_G
#define BESIDE1_3 S_A
#define BESIDE1_4 S_B
#define BESIDE1_5 T_A
#define BESIDE1_6 T_B
#define BESIDE1_7 T_C
#define BESIDE1_8 T_D S_GV(0)
#define BESIDE1_9 T_A
#define BESIDE1_10 T_B0
#define BESIDE1_11 T_C
#define BESIDE1_12 T_D0
#define BESIDE1_13 S_GV(1)
#define BESIDE1_14
#define BESIDE1_15
#define BESIDE1_16
#define BESIDE1_17 S_GV(2)
#define BESIDE1_18 S_GV(3)
#define BESIDE1_19
// Beside rows 8..11: the start of the stream of rows 12..15 and four turns (sub-steps 0..7). A turn also loads d of the two
// sub-steps after its own; where those are rows of the chain itself, the load is repeated behind the chain.
#define BESIDE2(k) BESIDE2_##k
#define BESIDE2_0 S_LOAD(12)
#define BESIDE2_1 S_REST
#define BESIDE2_2 S_G
#define BESIDE2_3 S_A
#define BESIDE2_4 S_B
#define BESIDE2_5 TURN_AT(0)
#define BESIDE2_6
#define BESIDE2_7 TURN_AT(1)
#define BESIDE2_8 S_GV(0)
#define BESIDE2_9 TURN_AT(2)
#define BESIDE2_10
#define BESIDE2_11 TURN_AT(3)
#define BESIDE2_12
#define BESIDE2_13 S_GV(1)
#define BESIDE2_14
#define BESIDE2_15
#define BESIDE2_16
#define BESIDE2_17 S_GV(2)
#define BESIDE2_18 S_GV(3)
#define BESIDE2_19
// Beside rows t..t+3 from row 12 on: the next stream's start and its first six turns (sub-steps 0..11).
#define NEXT_STREAM(k) NEXT_STREAM_##k
#define NEXT_STREAM_0 S_LOAD(tn)
#define NEXT_STREAM_1 S_REST
#define NEXT_STREAM_2 S_G
#define NEXT_STREAM_3 S_A
#define NEXT_STREAM_4 S_B
#define NEXT_STREAM_5 TURN_AT(0)
#define NEXT_STREAM_6
#define NEXT_STREAM_7 TURN_AT(1)
#define NEXT_STREAM_8 S_GV(0)
#define NEXT_STREAM_9 TURN_AT(2)
#define NEXT_STREAM_10
#define NEXT_STREAM_11 TURN_AT(3)
#define NEXT_STREAM_12
#define NEXT_STREAM_13 TURN_AT(4) S_GV(1)
#define NEXT_STREAM_14
#define NEXT_STREAM_15 TURN_AT(5)
#define NEXT_STREAM_16
#define NEXT_STREAM_17 S_GV(2)
#define NEXT_STREAM_18 S_GV(3)
#define NEXT_STREAM_19

void main(tensor wc, tensor AB, tensor v, tensor bt, tensor d)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
#define PX(e) PATX[e] = (float64)pat_of((e) & 15);
    PX(0) PX(1) PX(2) PX(3) PX(4) PX(5) PX(6) PX(7) PX(8) PX(9) PX(10) PX(11) PX(12) PX(13) PX(14) PX(15) PX(16) PX(17)
#undef PX
    const float64 zero = 0.f, grid = GRID;
    const uchar256 p15 = pat_of(15);

    for (int h = idx[0]; h < idx[0] + isz[0]; ++h) {
        float64 bt_rot = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, bt);
        float64 beta_g = DG(bt_rot, 0);
        int5 iw = {0, 0, h, 0, 0}, ia = iw, is = iw;
        float64 w0, w1, w2, w3, g0, g1, g2, g3, da, db, e0, e1, e2, e3;
        float128 X01 = pair(zero, zero), X23 = pair(zero, zero), ca01, ca23, cb01, cb23;
        uchar256 pa, pb;
        unsigned dp, pp;
        // rows 0..3: nothing before them
        S_LOAD(0) S_G S_GV(0) S_GV(1) S_GV(2) S_GV(3)
#define KEEP e0 = d0; e1 = d1; e2 = d2; e3 = d3;
        { const int t = 0, s = 0; CHAIN(BESIDE0) }
        // rows 4..7: their sub-steps are still in the registers
        da = e0; db = e1; T_A T_B0 T_C T_D0
        da = e2; db = e3; FINAL
        { const int t = 4, s = 4; CHAIN(BESIDE1) }
#undef KEEP
#define KEEP
        // rows 8..11: one more turn makes three, then the last two sub-steps
        da = e0; db = e1; dp = AT(D, 6); TURN
        FINAL
        { const int t = 8, s = 8; CHAIN(BESIDE2) }
        // bytes of d that the turns of a group's tail walk: 512 for each turn, none or less where the sixteen have just begun
        int span = 0;
#pragma nounroll
        for (int t = 12; t < GDP_SUB; t += 4) {
            const int grp = t >> 4, s = t & 15;
            span = s == 0 ? -512 : span + 1024;
            if (s == 0) {
                bt_rot = v_f32_mov_dual_group_all_b(bt_rot, 0xFFFFFFFF, 1, 2, 3, 0, WRA, bt_rot);
                beta_g = DG(bt_rot, 0);
            }
            // The rest of the stream. Its first turns ran beside the rows before these; d of the two sub-steps behind them is
            // loaded again, now that those rows are stored.
            if (grp == 0) {
                // rows 12..15: four turns are done
                da = LOC(AT(D, 8)); db = LOC(AT(D, 9));
                TURN_AT(4)
                FINAL
            } else {
                // six turns are done. Sub-steps 12..15, then 16..31, each in one piece; its last turn spreads the first
                // coefficients of the next sixteen.
                S_LOAD(t)
                da = LOC(AT(D, 12)); db = LOC(AT(D, 13));
                TURN_AT(6)
                g0 = DG(w0, 1); g1 = DG(w1, 1); g2 = DG(w2, 1); g3 = DG(w3, 1);
                TURN_AT(7)
                dp = AT(D, 18); pp = AT(PATX, 4);
                if (grp >= 2) {
                    S_LOAD(t)
                    TURN_AT(8) TURN_AT(9) TURN_AT(10) TURN_AT(11) TURN_AT(12) TURN_AT(13) TURN_AT(14)
                    g0 = DG(w0, 2); g1 = DG(w1, 2); g2 = DG(w2, 2); g3 = DG(w3, 2);
                    TURN_AT(15)
                    dp = AT(D, 34); pp = AT(PATX, 4);
                }
                // What is left of the stream: the turns of the sixteen under way (one, three or five) and its last two
                // sub-steps. The loop counts bytes of d, and its bound is carried from one group of rows to the next: worked
                // out here from t, it would hold the loop back by four bundles for every step of the sum.
                if (span > 0) {
#pragma nounroll
                    for (int q = 0; q < span; q += 512) TURN
                    FINAL
                }
            }
            const int tn = t < GDP_SUB - 4 ? t + 4 : t;     // after the last rows: once more for these, unused
            CHAIN(NEXT_STREAM)
        }
#define ZERO4(r_) is[1] = (r_); v_f32_st_tnsr(is, d, zero); is[1] = (r_) + 1; v_f32_st_tnsr(is, d, zero); \
        is[1] = (r_) + 2; v_f32_st_tnsr(is, d, zero); is[1] = (r_) + 3; v_f32_st_tnsr(is, d, zero);
        ZERO4(48) ZERO4(52) ZERO4(56) ZERO4(60)
#undef ZERO4
    }
}

#elif defined(NEXT)
// in0 S {64, 128, H}, in1 wc {64, 48, H}, in2 Z {64, 128, H}, out0 to {64, 128, H}
// Index space: {4 * H} (32 rows c per point).
void main(tensor S, tensor wc, tensor Z, tensor to)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const float64 grid = GRID;
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int h = i >> 2, c0 = 32 * (i & 3);
        const float64 G = lane_of(v_f32_ld_tnsr_b((int5){0, GDP_SUB - 1, h, 0, 0}, wc), 63);
        int5 ao = {0, c0, h, 0, 0}, as = ao;
#define SRC S
#define ZT Z
#define AZ ao
#define STEPZ
        STATE32
#undef SRC
#undef ZT
#undef AZ
#undef STEPZ
    }
}

#elif defined(LAST_CHUNK)
// Handles padded prompt tiles whose valid token count ends inside chunk `chunk = valid / 16`:
//   - If full (valid == 0 || valid >= 16*n): behaves identically to gdp_next on the last chunk; touches no pending rows.
//   - If partial (valid % 16 != 0): stores S before `chunk` into `to`, and populates KP[chunk & 1] and P[chunk & 1]
//     with chunk `chunk`'s pending k, d, E_tok rows so gdp_grid resumes bit-identically at position `valid`.
//   - If exact chunk boundary (valid > 0 && valid < 16*n && valid % 16 == 0): stores S behind chunk-1 into `to`, no pending rows.
// in0 S_in {64, 128, H}, in1 between {64, 128, H, n-1}, in2 wc_last {64, 48, H}, in3 Z_last {64, 128, H},
// in4 kq {128, 64, H, n}, in5 d {64, 64, H, n}, in6 eg {64, 16*n}, in7 slot {2} ([_, valid])
// out0 to {64, 128, H}, out1 KP {64, 224, H, 2}, out2 P {64, 64, H, 2}
// Scalar: n. Index space: {4 * H}.
__local__ float64 KPV[64];

void main(tensor S_in, tensor between, tensor wc_last, tensor Z_last,
          tensor kq, tensor d, tensor eg, tensor slot,
          tensor to, tensor KP, tensor P, int n)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const int valid = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, slot));
    const int full = (valid <= 0 || valid >= GDP_TOK * n);
    const int chunk = full ? (n - 1) : (valid >> 4);
    const int pending = !full && ((valid & (GDP_TOK - 1)) != 0);
    const int par = chunk & 1;
    const float64 grid = GRID;
    const int64 lane = (int64)V_LANE_ID_32;
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);

    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        const int h = i >> 2, part = i & 3;
        const float64 G = lane_of(v_f32_ld_tnsr_b((int5){0, GDP_SUB - 1, h, 0, 0}, wc_last), 63);
#define COPY_STATE(src_, set_, expr_) do { \
        _Pragma("unroll 4") for (int c = 32 * part; c < 32 * part + 32; ++c) { \
            const int5 at = {0, c, h, 0, 0}, of = {0, c, h, (set_), 0}; \
            const float64 x = v_f32_ld_tnsr_b(of, src_); \
            v_f32_st_tnsr(at, to, (expr_)); \
        } } while (0)
        if (full) {
            int5 ao = {0, 32 * part, h, 0, 0}, az = ao, as = ao;
#define ZT Z_last
#define AZ az
#define STEPZ az[1] += 1;
            if (n > 1) {
                ao[3] = n - 2;
#define SRC between
                STATE32
#undef SRC
            } else {
#define SRC S_in
                STATE32
#undef SRC
            }
#undef ZT
#undef AZ
#undef STEPZ
        } else if (chunk > 0) {
            COPY_STATE(between, chunk - 1, x);
        } else {
            COPY_STATE(S_in, 0, x);
        }
#undef COPY_STATE
        if (!pending) continue;

        if (part < 2) {
            // Transpose k[0..47][64*part .. 64*part+63] into KP columns 64*part..+63, and copy k rows 128..223.
            const int hf = part;
            // Store k rows and stage 48 rows (padded to 64 with 0) in KPV for 16x16 dual-group transpose.
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const float64 x0 = v_f32_ld_tnsr_b((int5){64 * hf,      t, h, chunk, 0}, kq);
                const float64 x1 = v_f32_ld_tnsr_b((int5){64 * hf, 16 + t, h, chunk, 0}, kq);
                const float64 x2 = v_f32_ld_tnsr_b((int5){64 * hf, 32 + t, h, chunk, 0}, kq);
                const float64 x3 = 0.f;
                v_f32_st_tnsr((int5){0, 128 + 2 * (     t) + hf, h, par, 0}, KP, x0);
                v_f32_st_tnsr((int5){0, 128 + 2 * (16 + t) + hf, h, par, 0}, KP, x1);
                v_f32_st_tnsr((int5){0, 128 + 2 * (32 + t) + hf, h, par, 0}, KP, x2);
#define PLACE(x_, g_, a_, b_, c_, d_, y_) v_f32_mov_dual_group_all_b((x_), 0xFFFFFFFF, g_, g_, g_, g_, MkWrA(a_, b_, c_, d_), (y_))
#define TRADE(g_) { float64 y = PLACE(x0, g_, 3, 0, 0, 0, x0); y = PLACE(x1, g_, 0, 3, 0, 0, y); \
                    y = PLACE(x2, g_, 0, 0, 3, 0, y); KPV[16 * (g_) + t] = PLACE(x3, g_, 0, 0, 0, 3, y); }
                TRADE(0) TRADE(1) TRADE(2) TRADE(3)
#undef TRADE
#undef PLACE
            }
            const int64 in_group = v_i32_and_b(lane, 15);
#pragma nounroll
            for (int c = 0; c < 64; c += 4) {
                float64 a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                const uchar256 p0 = PAT((c & 15) + 0), p1 = PAT((c & 15) + 1);
                const uchar256 p2 = PAT((c & 15) + 2), p3 = PAT((c & 15) + 3);
                for (int t = 0; t < 16; ++t) {
                    const float64 y = KPV[(c & 48) + t];
                    a0 = v_f32_sel_eq_i32_b(in_group, t, ELEM(y, p0), a0);
                    a1 = v_f32_sel_eq_i32_b(in_group, t, ELEM(y, p1), a1);
                    a2 = v_f32_sel_eq_i32_b(in_group, t, ELEM(y, p2), a2);
                    a3 = v_f32_sel_eq_i32_b(in_group, t, ELEM(y, p3), a3);
                }
                v_f32_st_tnsr((int5){0, 64 * hf + c + 0, h, par, 0}, KP, a0);
                v_f32_st_tnsr((int5){0, 64 * hf + c + 1, h, par, 0}, KP, a1);
                v_f32_st_tnsr((int5){0, 64 * hf + c + 2, h, par, 0}, KP, a2);
                v_f32_st_tnsr((int5){0, 64 * hf + c + 3, h, par, 0}, KP, a3);
            }
        } else if (part == 2) {
            for (int u = 0; u < GDP_SUB; ++u) {
                v_f32_st_tnsr((int5){0, u, h, par, 0}, P, v_f32_ld_tnsr_b((int5){0, u, h, chunk, 0}, d));
            }
        } else {
            float64 keep = e_first();
            for (int t = 0; t < GDP_TOK; ++t) {
                const float64 egv = lane_of(v_f32_ld_tnsr_b((int5){0, GDP_TOK * chunk + t, 0, 0, 0}, eg), h);
                const float64 x = keep * egv;
                const int ubase = 3 * t;
                const bool64 is_self = v_i32_cmp_geq_b(lane, ubase) & v_i32_cmp_less_b(lane, ubase + 3);
                keep = v_f32_mov_vb(1.f, 0, x, is_self, 0);
                v_f32_st_tnsr((int5){0, 48 + t, h, par, 0}, P, keep);
            }
        }
    }
}

#elif defined(OUT)
// in0 wc {64, 48, H, n}, in1 AB {64, 64, H, n}, in2 Y {64, 64, H, n}, out0 o {64, H, 16*n}
// Scalar: H. Index space: {H * n}.
//
// The 16 tokens of a point are straight code in 24 steps. A token takes 8 steps from its first load to its store and a step holds one
// part of each of the tokens under way, in four sets of registers: step k loads the row of G for token k, B and Y for token k-3,
// takes lane 63 for tokens k-2 and k-4, multiplies for k-5, adds 0 for k-7 and stores k-8.
void main(tensor wc, tensor AB, tensor Y, tensor o, int H)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    const uchar256 p15 = pat_of(15);
    int j = idx[0] / H, h = idx[0] - j * H;
    for (int i = idx[0]; i < idx[0] + isz[0]; ++i) {
        int5 iw = {0, 0, h, j, 0}, ib = iw, iy = iw, io = {0, h, GDP_TOK * j, 0, 0};
        float64 w0, w1, w2, w3, b0, b1, b2, b3, y0, y1, y2, y3, e0, e1, e2, e3, G0, G1, G2, G3, m0, m1, m2, m3, r0, r1, r2, r3;
#define LW(t, n) iw[1] = 3 * (t); w##n = v_f32_ld_tnsr_b(iw, wc);
#define LBY(t, n) ib[1] = 48 + (t); b##n = v_f32_ld_tnsr_b(ib, AB); iy[1] = (t); y##n = v_f32_ld_tnsr_b(iy, Y);
#define EL(n) e##n = ELEM(w##n, p15);
#define GD(n) G##n = DG(e##n, 3);
#define MC(n) m##n = v_f32_mac_b(G##n, b##n, y##n);
#define AD(n) r##n = m##n + 0.f;
#define PT(n) v_f32_st_tnsr(io, o, r##n); io[2] += 1;
        LW(0, 0)
        LW(1, 1)
        EL(0) LW(2, 2)
        EL(1) LBY(0, 0) LW(3, 3)
        GD(0) EL(2) LBY(1, 1) LW(4, 0)
        MC(0) GD(1) EL(3) LBY(2, 2) LW(5, 1)
        MC(1) GD(2) EL(0) LBY(3, 3) LW(6, 2)
        AD(0) MC(2) GD(3) EL(1) LBY(4, 0) LW(7, 3)
        PT(0) AD(1) MC(3) GD(0) EL(2) LBY(5, 1) LW(8, 0)
        PT(1) AD(2) MC(0) GD(1) EL(3) LBY(6, 2) LW(9, 1)
        PT(2) AD(3) MC(1) GD(2) EL(0) LBY(7, 3) LW(10, 2)
        PT(3) AD(0) MC(2) GD(3) EL(1) LBY(8, 0) LW(11, 3)
        PT(0) AD(1) MC(3) GD(0) EL(2) LBY(9, 1) LW(12, 0)
        PT(1) AD(2) MC(0) GD(1) EL(3) LBY(10, 2) LW(13, 1)
        PT(2) AD(3) MC(1) GD(2) EL(0) LBY(11, 3) LW(14, 2)
        PT(3) AD(0) MC(2) GD(3) EL(1) LBY(12, 0) LW(15, 3)
        PT(0) AD(1) MC(3) GD(0) EL(2) LBY(13, 1)
        PT(1) AD(2) MC(0) GD(1) EL(3) LBY(14, 2)
        PT(2) AD(3) MC(1) GD(2) LBY(15, 3)
        PT(3) AD(0) MC(2) GD(3)
        PT(0) AD(1) MC(3)
        PT(1) AD(2)
        PT(2) AD(3)
        PT(3)
#undef LW
#undef LBY
#undef EL
#undef GD
#undef MC
#undef AD
#undef PT
        if (++h == H) { h = 0; ++j; }
    }
}
#endif
