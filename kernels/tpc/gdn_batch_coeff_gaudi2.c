// gaudium_gdn_batch_coeff: the batched build of gaudium_gdn_chunk (gdn_chunk_gaudi2.c with -DGDN_BATCHED) with a fast
// path for C == 64. Same ABI, index space and outputs. For any other C it runs the kernel of gdn_chunk_gaudi2.c,
// included below unchanged with its entry point renamed, so that file and every other build of it stay byte-identical.
//   tpc-clang -march=gaudi2 -O2 -DGDN_BATCHED -x c++ -c gdn_batch_coeff_gaudi2.c   (gdn_chunk_gaudi2.c beside it)
#ifndef GDN_BATCHED
#define GDN_BATCHED
#endif
#if defined(CHAIN) || defined(VENDOR_EXP)
#error "gdn_batch_coeff_gaudi2.c is the plain batched build; CHAIN and VENDOR_EXP builds use gdn_chunk_gaudi2.c"
#endif
#ifdef COEFF_KH
// Per-key-head build: KK, QK, q and k hold one 64-row block per key head ({64 | 128, C, HV / GDN_REP, NCH}) and value head h
// reads key head h / GDN_REP. Every output keeps its value-head layout. C == 64 only (no reference path).
#include "gdn_shape.h"
#define main static gdn_chunk_main
#else
#define main gdn_chunk_main
#endif
#include "gdn_chunk_gaudi2.c"
#undef main

// C == 64 fast path. Every stored element comes from the same operations on the same operands as the loop of
// gdn_chunk_gaudi2.c (bit-identical outputs, checked in the simulator over random, special-value and partial-box
// inputs); only the lane placement and the schedule differ:
//  - exp of G[t] - G[u] is lane-wise, so rows that use few lanes share one exp: row te (lanes 0..15) rides in lanes
//    48..63 of row 32+te, and rows 16+te / 24+te (lanes 0..31 each) fill one vector; 40 exps per chunk instead of 64.
//    A pre-pass makes them, five independent exps per step and two steps deep, into local memory (E of every row) and
//    stores the identity and zero rows in their shadow.
//  - the rows run as a loop over four groups of 16 rows, unrolled within a group, and are software pipelined: the
//    loads of row t + 1 come before the stores of row t, with two coordinate sets taking turns. The GQ0 and AK
//    products of a row and the An products E * (-beta) of two rows are two-vector multiplies (each half is the same
//    mul); their operand order is fixed by the instruction, where the compiler may swap the operands of a plain mul.
//  - every product has the operands, the operand order and the negation placement of that loop as compiled:
//    Pn = QK * (-E), An = KK * (E * (-beta)), GQ0 = Gamma * q, AK = k * (-tail) (beta, Gamma and tail broadcast
//    from the same vectors; negating beta before the broadcast moves the same bits).
//  - identity rows come from a table in local memory, written once per call.
//  - .text stays at most 32 KiB, so a launch keeps the short (32 KiB) instruction prefetch.
__local__ float64 IDT[64];   // identity rows of M3 (rows C..2C-1)
__local__ float64 NE[66];    // E of each row of the current chunk; entries 64, 65 are read ahead, unused
// per-lane shuffle pattern: lanes 0..31 take element e of their group, lanes 32..63 element (e + 8) & 15
static inline uchar256 pat_rot8(int64 lane) {
    const int64 s = ((lane & 15) + ((lane >> 5) << 3)) & 15;
    const int64 e = (s & 7) | ((s >> 3) << 5) | 0x80;
    const int64 w = e | (e << 8) | (e << 16) | (e << 24);
    return *(const uchar256*)&w;
}
// DEXP split in two stages (same operations, same order): S1C up to the reduced argument r and the exponent bits n,
// S2C the polynomial, the exponent add and the 1e-30 flush (dst = E). Each shuffle's income is its source.
#define S1C(r_, n_, src, pt_, sub) { const float64 x_ = v_f32_shuffle_b((src), (pt_), 0, (src)); \
    const float64 d_ = v_f32_max_b(x_ - (sub), -87.0f); \
    const float64 z_ = v_f32_nearbyint_b(d_ * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 rr_ = v_f32_mac_b(z_, -0.693359375f, d_, 0, 1, 0); r_ = v_f32_mac_b(z_, 2.12194440e-4f, rr_, 0, 1, 0); \
    n_ = v_i32_shl_b(v_convert_f32_to_i32_b(z_, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); }
#define S2C(dst, r_, n_) { float64 p_ = v_f32_mac_b(r_, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    p_ = v_f32_mac_b(p_, r_, (float64)0.04166822507977486f, 0, 1, 0); p_ = v_f32_mac_b(p_, r_, (float64)0.1666642129421234f, 0, 1, 0); \
    p_ = v_f32_mac_b(p_, r_, (float64)0.49999991059303284f, 0, 1, 0); p_ = v_f32_mac_b(p_, r_, (float64)1.0f, 0, 1, 0); \
    p_ = v_f32_mac_b(p_, r_, (float64)1.0f, 0, 1, 0); \
    int64 b_ = v_i32_add_b(*(int64*)&p_, (n_), 0, 0, 1, 0); float64 e_ = *(float64*)&b_; \
    dst = v_f32_sel_less_f32_b(e_, tiny, zero, e_); }
// stage 1 of the five exps of pre-pass step k (patterns pk = element k, pk8 = element 8 + k)
#define S1STEP { S1C(ra0, na0, GA, pk, GUA); S1C(ra1, na1, GA, pk8, GUA); S1C(rbb, nbb, GB, pk, GUB); \
    S1C(rc0, nc0, G3, pk, G); S1C(rc1, nc1, G3, pk8, G); }
// E of the eight rows of step k, masked (u > t) to +0, unpacked into NE
#define NESTORE(k_) { \
    NE[32 + (k_)] = v_f32_sel_grt_i32_b(lane, 32 + (k_), zero, a0); \
    NE[(k_)] = v_f32_sel_grt_i32_b(lane, (k_), zero, REP_GROUP(a0, 3)); \
    NE[40 + (k_)] = v_f32_sel_grt_i32_b(lane, 40 + (k_), zero, a1); \
    NE[8 + (k_)] = v_f32_sel_grt_i32_b(lane, 8 + (k_), zero, REP_GROUP(a1, 3)); \
    NE[16 + (k_)] = v_f32_sel_grt_i32_b(lane, 16 + (k_), zero, bb); \
    NE[24 + (k_)] = v_f32_sel_grt_i32_b(lane, 24 + (k_), zero, MOVDG_ALL(bb, 2, 3, 2, 3, bb)); \
    NE[48 + (k_)] = v_f32_sel_grt_i32_b(lane, 48 + (k_), zero, c0); \
    NE[56 + (k_)] = v_f32_sel_grt_i32_b(lane, 56 + (k_), zero, c1); }
// the rows of every output that do not depend on the data: identity row 64 + t of M3, zero rows t of AK and 64 + t of GQ0
#define ZROW() { v_f32_st_tnsr(z2, M3, IDT[zt]); v_f32_st_tnsr(z0, AK, zero); v_f32_st_tnsr(z1, AK, zero); \
    v_f32_st_tnsr(z2, GQ0, zero); v_f32_st_tnsr(z3, GQ0, zero); NEXT(z); ++zt; }
#define ZROWS() { ZROW(); ZROW(); ZROW(); ZROW(); ZROW(); ZROW(); ZROW(); ZROW(); }
#define COORDS(p, t0) int5 p##0 = {0, (t0), h, j, 0}, p##1 = {64, (t0), h, j, 0}, p##2 = {0, 64 + (t0), h, j, 0}, p##3 = {64, 64 + (t0), h, j, 0}
#define NEXT(p) { p##0[1] += 1; p##1[1] += 1; p##2[1] += 1; p##3[1] += 1; }
// GQ0 row t and AK row 64 + t, each one two-vector multiply with the operand order of the loop of gdn_chunk_gaudi2.c as compiled
// (Gamma first: the pair (Gamma, Gamma) times (q0, q1); k first: the pair (k0, k1) times (-tail, -tail))
#define ROWX2(SA0, SA1) { float128 gg_; gg_.v1 = gd; gg_.v2 = gd; const float128 gq_ = v_f32_mul_x2_b(gg_, q0c, q1c); \
    float128 kk_; kk_.v1 = k0c; kk_.v2 = k1c; const float128 ak_ = v_f32_mul_x2_b(kk_, nd, nd); \
    v_f32_st_tnsr(SA0, GQ0, gq_.v1); v_f32_st_tnsr(SA1, GQ0, gq_.v2); v_f32_st_tnsr(c2, AK, ak_.v1); v_f32_st_tnsr(c3, AK, ak_.v2); }
// the stores of row t_: Pn = QK * (-E), An = KK * (E * (-beta)) (in_ is E * (-beta), made for two rows at once), GQ0, AK;
// then the store coordinates advance by two rows (the other set serves the row in between)
#ifdef COEFF_KH
// the key-head load coordinates K* of a store set advance with it
#define ADV_K(SA0, SA1) K##SA0[1] += 2; K##SA1[1] += 2;
#else
#define ADV_K(SA0, SA1)
#endif
#define ROWST(t_, e_, in_, SA0, SA1) { const float64 nE_ = -(e_); v_f32_st_tnsr(SA0, M3, QKc * nE_); \
    v_f32_st_tnsr(SA0, An, v_f32_sel_geq_i32_b(lane, (t_), zero, KKc * (in_))); \
    ROWX2(SA0, SA1) \
    SA0[1] += 2; SA1[1] += 2; ADV_K(SA0, SA1) c2[1] += 1; c3[1] += 1; }
#ifdef COEFF_KH
#define LDROW(LA0, LA1) const float64 KKn = v_f32_ld_tnsr_b(K##LA0, KK), QKn = v_f32_ld_tnsr_b(K##LA0, QK); \
    const float64 q0n = v_f32_ld_tnsr_b(K##LA0, q), k0n = v_f32_ld_tnsr_b(K##LA0, k), q1n = v_f32_ld_tnsr_b(K##LA1, q), k1n = v_f32_ld_tnsr_b(K##LA1, k);
#else
#define LDROW(LA0, LA1) const float64 KKn = v_f32_ld_tnsr_b(LA0, KK), QKn = v_f32_ld_tnsr_b(LA0, QK); \
    const float64 q0n = v_f32_ld_tnsr_b(LA0, q), k0n = v_f32_ld_tnsr_b(LA0, k), q1n = v_f32_ld_tnsr_b(LA1, q), k1n = v_f32_ld_tnsr_b(LA1, k);
#endif
#define NEXTROW() { KKc = KKn; QKc = QKn; q0c = q0n; k0c = k0n; q1c = q1n; k1c = k1n; }
// rows t_ (even) and t_ + 1, software pipelined: the tensor loads of the next row come before the stores of a row, the
// broadcasts of the next row after them (each shuffle reuses the register of the value it replaces). The An products
// E * (-beta) of both rows are one two-vector multiply, E first: the pair (E[t_], E[t_ + 1]) times (-beta[t_],
// -beta[t_ + 1]); the pair of rows t_ + 2, t_ + 3 is read from local memory before the stores of row t_.
// Row t_ stores with A* and loads row t_ + 1 with B*, row t_ + 1 the other way round.
#define PAIR(t_, p1_, p2_) { \
    bd1 = v_f32_shuffle_b(Br, (p1_), 0, bd1); \
    const float128 in_ = v_f32_mul_x2_b(eec, bd, bd1); \
    float128 een_; \
    { LDROW(B0, B1) \
      een_.v1 = NE[(t_) + 2]; een_.v2 = NE[(t_) + 3]; \
      ROWST(t_, eec.v1, in_.v1, A0, A1) \
      gd = v_f32_shuffle_b(Mr, (p1_), 0, gd); nd = v_f32_shuffle_b(Nr, (p1_), 0, nd); \
      NEXTROW() } \
    { LDROW(A0, A1) \
      ROWST((t_) + 1, eec.v2, in_.v2, B0, B1) \
      bd = v_f32_shuffle_b(Br, (p2_), 0, bd); gd = v_f32_shuffle_b(Mr, (p2_), 0, gd); nd = v_f32_shuffle_b(Nr, (p2_), 0, nd); \
      NEXTROW() } \
    eec = een_; }
__local__ float64 RT[12];   // REP_GROUP of -beta, Gamma, -tail for groups 0..3
// rows 16 g .. 16 g + 15 (g is the loop index), fully unrolled in pairs; the broadcast sources of group g come from RT
#define GROUP(g) { \
    const float64 Br = RT[3 * (g)], Mr = RT[3 * (g) + 1], Nr = RT[3 * (g) + 2]; \
    int5 c2 = {0, 64 + 16 * (g), h, j, 0}, c3 = {64, 64 + 16 * (g), h, j, 0}; \
    { const uchar256 p0 = pat_of(0); bd = v_f32_shuffle_b(Br, p0, 0, bd); gd = v_f32_shuffle_b(Mr, p0, 0, gd); nd = v_f32_shuffle_b(Nr, p0, 0, nd); } \
    _Pragma("unroll 8") \
    for (int te = 0; te < 16; te += 2) { \
        const int t = 16 * (g) + te; \
        PAIR(t, pat_of(te + 1), pat_of((te + 2) & 15)); \
    } }

void main(tensor gbT, tensor KK, tensor QK, tensor q, tensor k,
          tensor M3, tensor An, tensor gb2, tensor GQ0, tensor AK, tensor gL, int C, int HV)
{
#ifdef COEFF_KH
    if (C != 64) return;
#else
    if (C != 64) { gdn_chunk_main(gbT, KK, QK, q, k, M3, An, gb2, GQ0, AK, gL, C, HV); return; }
#endif
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const float tiny = 1e-30f;
    const float64 zero = 0.f;
#pragma unroll 8
    for (int t = 0; t < 64; ++t) IDT[t] = v_f32_sel_eq_i32_b(lane, t, 1.f, zero);
    NE[64] = zero; NE[65] = zero;
    const uchar256 prot = pat_rot8(lane);
    const int end = idx[0] + isz[0];
    int h = idx[0] % HV, j = idx[0] / HV;
    for (int i = idx[0]; i < end; ++i) {
        int5 gc = {0, h, j, 0, 0};
        const float64 G = v_f32_ld_tnsr_b(gc, gbT);
        gc[1] = 64 + h;
        const float64 B = v_f32_ld_tnsr_b(gc, gbT);
        const float64 G3 = REP_GROUP(G, 3);
        float64 Gam, tail;
        // E of every row into NE, plus the identity and zero rows:
        //   rows k, 8 + k ride in lanes 48..63 of rows 32 + k, 40 + k; rows 16 + k, 24 + k share one vector;
        //   rows 48 + k, 56 + k use every lane. Step 0 also makes Gamma, tail and gL.
        {
            const float64 GA = MOVDG_ALL(G, 2, 2, 2, 0, G), GUA = MOVDG_ALL(G, 0, 1, 2, 0, G);
            const float64 G1 = REP_GROUP(G, 1);
            const float64 GB = v_f32_shuffle_b(G1, prot, 0, G1), GUB = MOVDG_ALL(G, 0, 1, 0, 1, G);
            COORDS(z, 0);
            int zt = 0;
            float64 a0 = zero, a1 = zero, bb = zero, c0 = zero, c1 = zero;   // E of step k
            uchar256 pk = pat_of(0), pk8 = pat_of(8);  // patterns of the next stage-1 step
            float64 ra0, ra1, rbb, rc0, rc1; int64 na0, na1, nbb, nc0, nc1;   // stage-1 state of the next step
            // stage 1 of step 0 with the setup exps
            {
                S1STEP
                const float64 glv = v_f32_shuffle_b(G3, pat_of(15), 0, G3);     /* bcast(G, C - 1) */
                Gam = DEXP(G); tail = DEXP(glv - G); float64 gl = DEXP(glv);
                Gam = v_f32_sel_less_f32_b(Gam, tiny, zero, Gam);
                tail = v_f32_sel_less_f32_b(tail, tiny, zero, tail);
                gl = v_f32_sel_less_f32_b(gl, tiny, zero, gl);
                int5 c = {0, 0, h, j, 0}; v_f32_st_tnsr(c, gL, gl); c[1] = 0; v_f32_st_tnsr(c, gb2, Gam); c[1] = 1; v_f32_st_tnsr(c, gb2, B);
                pk = pat_of(1); pk8 = pat_of(9);
            }
            // step k: stage 2 of step k, stage 1 of step k + 1
#pragma unroll 1
            for (int k = 0; k < 7; ++k) {
                ZROWS()
                const float64 pa0 = ra0, pa1 = ra1, pbb = rbb, pc0 = rc0, pc1 = rc1;
                const int64 qa0 = na0, qa1 = na1, qbb = nbb, qc0 = nc0, qc1 = nc1;
                S1STEP
                pk = pat_of((k + 2) & 7); pk8 = pat_of(((k + 2) & 7) + 8);
                S2C(a0, pa0, qa0); S2C(a1, pa1, qa1); S2C(bb, pbb, qbb); S2C(c0, pc0, qc0); S2C(c1, pc1, qc1);
                NESTORE(k)
            }
            ZROWS()
            S2C(a0, ra0, na0); S2C(a1, ra1, na1); S2C(bb, rbb, nbb); S2C(c0, rc0, nc0); S2C(c1, rc1, nc1);
            NESTORE(7)
        }
        const float64 ntail = -tail, nB = -B;
        // rows: products and stores
        float64 bd = zero, bd1 = zero, gd = zero, nd = zero;
        // row 0 operands; the row loops load row t + 1 (row 64 lies outside every tensor: padding, unused)
        int5 A0 = {0, 0, h, j, 0}, A1 = {64, 0, h, j, 0}, B0 = {0, 1, h, j, 0}, B1 = {64, 1, h, j, 0};
#ifdef COEFF_KH
        const int kh = h / GDN_REP;
        int5 KA0 = {0, 0, kh, j, 0}, KA1 = {64, 0, kh, j, 0}, KB0 = {0, 1, kh, j, 0}, KB1 = {64, 1, kh, j, 0};
        float64 KKc = v_f32_ld_tnsr_b(KA0, KK), QKc = v_f32_ld_tnsr_b(KA0, QK);
        float64 q0c = v_f32_ld_tnsr_b(KA0, q), k0c = v_f32_ld_tnsr_b(KA0, k), q1c = v_f32_ld_tnsr_b(KA1, q), k1c = v_f32_ld_tnsr_b(KA1, k);
#else
        float64 KKc = v_f32_ld_tnsr_b(A0, KK), QKc = v_f32_ld_tnsr_b(A0, QK);
        float64 q0c = v_f32_ld_tnsr_b(A0, q), k0c = v_f32_ld_tnsr_b(A0, k), q1c = v_f32_ld_tnsr_b(A1, q), k1c = v_f32_ld_tnsr_b(A1, k);
#endif
        float128 eec; eec.v1 = NE[0]; eec.v2 = NE[1];
        RT[0] = REP_GROUP(nB, 0); RT[1] = REP_GROUP(Gam, 0); RT[2] = REP_GROUP(ntail, 0);
        RT[3] = REP_GROUP(nB, 1); RT[4] = REP_GROUP(Gam, 1); RT[5] = REP_GROUP(ntail, 1);
        RT[6] = REP_GROUP(nB, 2); RT[7] = REP_GROUP(Gam, 2); RT[8] = REP_GROUP(ntail, 2);
        RT[9] = REP_GROUP(nB, 3); RT[10] = REP_GROUP(Gam, 3); RT[11] = REP_GROUP(ntail, 3);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) GROUP(g);
        if (++h == HV) { h = 0; ++j; }
    }
}
