// gaudium_gdn_f32b: the committed prompt build of the gated DeltaNet recurrence (gdn_f32v_gaudi2.c, flags = 0) with the
// state held still for four rows at a time.
//
//   row by row:  a = S'k, d = beta (v - g a), S = g S + k (x) d, o = S'q          (S' = transpose, one pass each)
//   four rows:   A = S0'K and R = S0'Q for all four rows, then every row corrects its a and o with the d of the rows before
//                it in the block: S_t = G_t S0 + sum_i W_it k_i (x) d_i, where G_t and W_it are products of the gates and
//                the inner products k_i.k_t and k_i.q_t are 16 numbers. One pass then stores S = G S0 + sum_i k_i (x) (W d)_i.
//
// The state is read three times and written once per block, where the row form reads and writes it once per row and spends a
// multiply per vector and row on the gate. The recurrence is the same, its FP32 roundings are not: this is a new numerical path.
//
// The columns v of S never meet in the recurrence, so a point is half a value head (64 of its 128 columns) and the work
// spreads over 2 HV points. Both halves form the same 16 inner products.
//
// Inputs / outputs: those of gdn_f32v_gaudi2.c. S blob vector n = (p * 8 + vb) * 2 + half, lane 16 g + i holds S[c][v] with
// c = 64 half + 16 g + p and v = 16 vb + i. Half x of a head owns vb 4x..4x+3. T is a multiple of four; S_ckpt is not written.
// slot {2} = [slot, valid rows]: a row past the valid ones is taken with g = 1 and beta = 0, which leaves the state as it is, so a
// padded tile stores the state after its last valid row. The o of such a row is not the prompt's.
// Index space {2 HV}: point 2 h + x.
//
// -DREPLAY builds direct_gdn_f32bc, the same for a prompt tile that may follow rows whose updates are not in the state yet. Its
// inputs and outputs are those of gdn_f32r_gaudi2.c: it first applies the updates of the previous step's rows (pk, pd, peg), row by
// row and to the bit as that kernel does, then runs this tile's rows as above. cur0 carries the first cursor and, in its high seven
// bits, the tile's valid rows, never 0: the state it stores is the one after them, so it leaves no update to replay (dr is not
// written).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define BLEND2(a, s0, s1, s2, s3, w0, w1, w2, w3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, MkWrA(w0, w1, w2, w3), (inc))
#define BC0(x) ({ float64 _x = (x); _x = v_f32_shuffle_b(_x, P0, 0, _x); MOVDG_ALL(_x, 0, 0, 0, 0, _x); })
#define PAT(e) ((unsigned char)(((e) & 7) | (((e) >> 3) << 5) | 0x80))

// One array, so that the loops below may read one step ahead of S (into KB) and of KB (into PATS), unused.
__local__ float64 LM[288];
#define S LM            // 0..127    [p][half][vb]: the 64 columns of this point
#define KB (LM + 128)   // 128..255  [p][half][row]: k of the block's rows, one element per dual group in its every lane
#define PATS (LM + 256) // 256..271  a shuffle: element p of each dual group into its every lane; entry 16 is read ahead, unused
#define KV (LM + 272)   // 272..279  [row][half]: k of the block's rows
#define QV (LM + 280)   // 280..287  the same for q

static inline float128 pair(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }

// Four accumulators (one per vb, a partial sum in each dual group) -> 64 contiguous columns, each summed over the groups.
#define COLUMNS(dst, a, b, c, d) { \
    const float64 x0_ = BLEND2(b, 0, 1, 0, 3, 0, 3, 0, 3, a); \
    float64 y0_ = MOVDG_ALL(a, 1, 0, 3, 0, a); y0_ = BLEND2(b, 0, 0, 0, 2, 0, 3, 0, 3, y0_); \
    const float64 x1_ = BLEND2(d, 0, 1, 0, 3, 0, 3, 0, 3, c); \
    float64 y1_ = MOVDG_ALL(c, 1, 0, 3, 0, c); y1_ = BLEND2(d, 0, 0, 0, 2, 0, 3, 0, 3, y1_); \
    const float64 l_ = x0_ + y0_, h_ = x1_ + y1_;                       /* a01 b01 a23 b23 | c01 d01 c23 d23 */ \
    const float64 z_ = BLEND2(h_, 0, 0, 2, 3, 0, 0, 3, 3, l_); \
    float64 w_ = MOVDG_ALL(l_, 2, 3, 0, 0, l_); w_ = BLEND2(h_, 0, 0, 0, 1, 0, 0, 3, 3, w_); \
    dst = z_ + w_; }

// S0' of the four 128-vectors in x (local memory). KEEP stores the broadcast elements for the update pass. One step is one
// [p][half] group of S, software pipelined: the state and the elements of the next step are made beside the products of this one.
#define ELEMENTS(e_, pat_, c_) { \
    c_##0 = v_f32_shuffle_b(x_[e_], pat_, 0, c_##0); c_##1 = v_f32_shuffle_b(x_[2 + (e_)], pat_, 0, c_##1); \
    c_##2 = v_f32_shuffle_b(x_[4 + (e_)], pat_, 0, c_##2); c_##3 = v_f32_shuffle_b(x_[6 + (e_)], pat_, 0, c_##3); }
#define PRODUCTS(s_, c_) { \
    a0 = v_f32_mac_x2_b(s_##0, c_##0, c_##0, a0, 0, 1, 0); a1 = v_f32_mac_x2_b(s_##0, c_##1, c_##1, a1, 0, 1, 0); \
    a2 = v_f32_mac_x2_b(s_##0, c_##2, c_##2, a2, 0, 1, 0); a3 = v_f32_mac_x2_b(s_##0, c_##3, c_##3, a3, 0, 1, 0); \
    b0 = v_f32_mac_x2_b(s_##1, c_##0, c_##0, b0, 0, 1, 0); b1 = v_f32_mac_x2_b(s_##1, c_##1, c_##1, b1, 0, 1, 0); \
    b2 = v_f32_mac_x2_b(s_##1, c_##2, c_##2, b2, 0, 1, 0); b3 = v_f32_mac_x2_b(s_##1, c_##3, c_##3, b3, 0, 1, 0); }
#define STATE4(s0_, s1_, n_) { s0_.v1 = S[n_]; s0_.v2 = S[(n_) + 1]; s1_.v1 = S[(n_) + 2]; s1_.v2 = S[(n_) + 3]; }
#define HOLD(n_, c_) if (keep) { KB[n_] = c_##0; KB[(n_) + 1] = c_##1; KB[(n_) + 2] = c_##2; KB[(n_) + 3] = c_##3; }
#define PROJECT(x, r0, r1, r2, r3, KEEP) { \
    __local__ float64* x_ = x; const int keep = KEEP; \
    float128 a0 = {0.f, 0.f}, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0, u0, u1, w0, w1; \
    float64 c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f; \
    STATE4(u0, u1, 0) ELEMENTS(0, (uchar256)PATS[0], c) \
    for (int p = 0; p < 16; ++p) { \
        const int n = p * 8; \
        const uchar256 pat = (uchar256)PATS[p], next = (uchar256)PATS[p + 1]; \
        STATE4(w0, w1, n + 4) \
        HOLD(n, c) \
        ELEMENTS(1, pat, f) \
        PRODUCTS(u, c) \
        STATE4(u0, u1, n + 8) \
        HOLD(n + 4, f) \
        ELEMENTS(0, next, c) \
        PRODUCTS(w, f) \
    } \
    COLUMNS(r0, a0.v1, a0.v2, b0.v1, b0.v2) COLUMNS(r1, a1.v1, a1.v2, b1.v1, b1.v2) \
    COLUMNS(r2, a2.v1, a2.v2, b2.v1, b2.v2) COLUMNS(r3, a3.v1, a3.v2, b3.v1, b3.v2) }

// 16 inner products -> one vector, product j in lane rev4(j) of every dual group.
#define DOT(x, i, y, j) v_f32_mac_b(x[2 * (i) + 1], y[2 * (j) + 1], x[2 * (i)] * y[2 * (j)], 0, 1, 0)
static inline float64 fold(float64 a, float64 b, uint64 bit, uchar256 pat)
{
    const float64 p = v_f32_sel_eq_u32_b(bit, 0, a, b);
    float64 q = v_f32_sel_eq_u32_b(bit, 0, b, a);
    q = v_f32_shuffle_b(q, pat, 0, q);
    return p + q;
}
#define TAKE(e) v_f32_shuffle_b(gram, (uchar256)PAT(e), 0, gram)

#ifdef REPLAY
void main(tensor S_in, tensor q, tensor k, tensor v, tensor eg, tensor beta, tensor pk, tensor pd, tensor peg, tensor slot,
          tensor cursor, tensor cur0, tensor o, tensor S_out, tensor dr, int T, int flags)
#else
void main(tensor S_in, tensor q, tensor k, tensor v, tensor eg, tensor beta, tensor slot,
          tensor o, tensor S_out, tensor S_ckpt, int T, int flags)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 P0 = PAT(0);
    const int5 zc = {0, 0, 0, 0, 0};
#ifdef REPLAY
    const int slot_in = 0, control = s_i32_ld_g(gen_addr(zc, cur0));
    const int NR = s_i32_ld_g(gen_addr(zc, cursor)) == (control & 0x00FFFFFF) ? 0 : s_i32_ld_g(gen_addr(zc, slot)) + 1;
    int Te = control >> 24;
    if (Te > T) Te = T;
#else
    const int slot_in = s_i32_ld_g(gen_addr(zc, slot));
    int Te = T;
    if (get_dim_size(slot, 0) >= 2) { const int5 c1 = {1, 0, 0, 0, 0}; const int nv = s_i32_ld_g(gen_addr(c1, slot)); if (nv < Te) Te = nv; }
#endif
    const uint64 lane = read_lane_id_4b_b();
    const uint64 b3 = lane & 8, b2 = lane & 4, b1 = lane & 2, b0 = lane & 1;
    const uchar256 l16 = (uchar256)(lane & 15 | (lane & 15) << 8 | (lane & 15) << 16 | (lane & 15) << 24);
#define XOR(s) ({ const uchar256 e_ = l16 ^ (unsigned char)(s); ((e_ & 7) | ((e_ >> 3) << 5)) | 0x80; })
    const uchar256 XP8 = XOR(8), XP4 = XOR(4), XP2 = XOR(2), XP1 = XOR(1);
    PATS[0] = (float64)(uchar256)PAT(0); PATS[1] = (float64)(uchar256)PAT(1); PATS[2] = (float64)(uchar256)PAT(2); PATS[3] = (float64)(uchar256)PAT(3); PATS[4] = (float64)(uchar256)PAT(4); PATS[5] = (float64)(uchar256)PAT(5); PATS[6] = (float64)(uchar256)PAT(6); PATS[7] = (float64)(uchar256)PAT(7);
    PATS[8] = (float64)(uchar256)PAT(8); PATS[9] = (float64)(uchar256)PAT(9); PATS[10] = (float64)(uchar256)PAT(10); PATS[11] = (float64)(uchar256)PAT(11); PATS[12] = (float64)(uchar256)PAT(12); PATS[13] = (float64)(uchar256)PAT(13); PATS[14] = (float64)(uchar256)PAT(14); PATS[15] = (float64)(uchar256)PAT(15);

    for (int x = idx[0]; x < idx[0] + isz[0]; ++x) {
        const int h = x >> 1, vh = x & 1;
        int5 sc = {0, 0, h, slot_in, 0};
        for (int p = 0; p < 16; ++p) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { sc[1] = (p * 8 + 4 * vh + (j & 3)) * 2 + (j >> 2); S[p * 8 + j] = v_f32_ld_tnsr_b(sc, S_in); }
        }
#ifdef REPLAY
        // S = g S + k (x) d of each row the state does not hold yet: gdn_f32r_gaudi2.c's expression on this half's columns
        for (int t = 0; t < NR; ++t) {
            int5 kc = {0, h, t, 0, 0}, dc = {0, 4 * vh, h, t, 0};
            const int5 gc = {h, t, 0, 0, 0};
            const float64 g = BC0(v_f32_ld_tnsr_b(gc, peg)), k0 = v_f32_ld_tnsr_b(kc, pk);
            kc[0] = 64;
            const float64 k1 = v_f32_ld_tnsr_b(kc, pk);
            float64 d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { dc[1] = 4 * vh + j; d[j] = v_f32_ld_tnsr_b(dc, pd); }
            for (int p = 0; p < 16; ++p) {
                const uchar256 pat = (uchar256)PATS[p];
                const float64 b0 = v_f32_shuffle_b(k0, pat, 0, k0), b1 = v_f32_shuffle_b(k1, pat, 0, k1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    S[p * 8 + j] = v_f32_mac_b(b0, d[j], S[p * 8 + j] * g, 0, 1, 0);
                    S[p * 8 + 4 + j] = v_f32_mac_b(b1, d[j], S[p * 8 + 4 + j] * g, 0, 1, 0);
                }
            }
        }
#endif
        for (int t0 = 0; t0 < Te; t0 += 4) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int5 c = {0, h, t0 + i, 0, 0};
                KV[2 * i] = v_f32_ld_tnsr_b(c, k); QV[2 * i] = v_f32_ld_tnsr_b(c, q);
                c[0] = 64;
                KV[2 * i + 1] = v_f32_ld_tnsr_b(c, k); QV[2 * i + 1] = v_f32_ld_tnsr_b(c, q);
            }
            float64 A0, A1, A2, A3, R0, R1, R2, R3;
            PROJECT(KV, A0, A1, A2, A3, 1)
            PROJECT(QV, R0, R1, R2, R3, 0)

            // products j: k1k0 k2k0 k2k1 k3k0 | k3k1 k3k2 k0q0 k0q1 | k1q1 k0q2 k1q2 k2q2 | k0q3 k1q3 k2q3 k3q3
            float64 gram;
            {
                const float64 m0 = fold(fold(DOT(KV, 1, KV, 0), DOT(KV, 2, KV, 0), b3, XP8), fold(DOT(KV, 2, KV, 1), DOT(KV, 3, KV, 0), b3, XP8), b2, XP4);
                const float64 m1 = fold(fold(DOT(KV, 3, KV, 1), DOT(KV, 3, KV, 2), b3, XP8), fold(DOT(KV, 0, QV, 0), DOT(KV, 0, QV, 1), b3, XP8), b2, XP4);
                const float64 m2 = fold(fold(DOT(KV, 1, QV, 1), DOT(KV, 0, QV, 2), b3, XP8), fold(DOT(KV, 1, QV, 2), DOT(KV, 2, QV, 2), b3, XP8), b2, XP4);
                const float64 m3 = fold(fold(DOT(KV, 0, QV, 3), DOT(KV, 1, QV, 3), b3, XP8), fold(DOT(KV, 2, QV, 3), DOT(KV, 3, QV, 3), b3, XP8), b2, XP4);
                gram = fold(fold(m0, m1, b1, XP2), fold(m2, m3, b1, XP2), b0, XP1);
                float64 r = MOVDG_ALL(gram, 1, 2, 3, 0, gram); gram = gram + r;
                r = MOVDG_ALL(gram, 2, 3, 0, 1, gram); gram = gram + r;
            }
            // lane of product j: rev4(j)
            const float64 k10 = TAKE(0), k20 = TAKE(8), k21 = TAKE(4), k30 = TAKE(12), k31 = TAKE(2), k32 = TAKE(10);
            const float64 q00 = TAKE(6), q01 = TAKE(14), q11 = TAKE(1), q02 = TAKE(9), q12 = TAKE(5), q22 = TAKE(13);
            const float64 q03 = TAKE(3), q13 = TAKE(11), q23 = TAKE(7), q33 = TAKE(15);

            float64 vv[4], g[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int5 c = {64 * vh, h, t0 + i, 0, 0}, hc = {h, t0 + i, 0, 0, 0};
                vv[i] = v_f32_ld_tnsr_b(c, v);
                g[i] = BC0(v_f32_ld_tnsr_b(hc, eg)); b[i] = BC0(v_f32_ld_tnsr_b(hc, beta));
                const bool past = t0 + i >= Te;
                g[i] = v_f32_mov_b(1.f, 0, g[i], past); b[i] = v_f32_mov_b(0.f, 0, b[i], past);
            }
            const float64 G0 = g[0], G1 = G0 * g[1], G2 = G1 * g[2], G3 = G2 * g[3];
            const float64 w01 = g[1], w02 = g[1] * g[2], w12 = g[2], w03 = w02 * g[3], w13 = g[2] * g[3], w23 = g[3];
            const float64 d0 = (vv[0] - g[0] * A0) * b[0];
            const float64 a1 = v_f32_mac_b(d0, k10, A1 * G0, 0, 1, 0);
            const float64 d1 = (vv[1] - g[1] * a1) * b[1];
            const float64 a2 = v_f32_mac_b(d1, k21, v_f32_mac_b(d0, w01 * k20, A2 * G1, 0, 1, 0), 0, 1, 0);
            const float64 d2 = (vv[2] - g[2] * a2) * b[2];
            const float64 a3 = v_f32_mac_b(d2, k32, v_f32_mac_b(d1, w12 * k31, v_f32_mac_b(d0, w02 * k30, A3 * G2, 0, 1, 0), 0, 1, 0), 0, 1, 0);
            const float64 d3 = (vv[3] - g[3] * a3) * b[3];
            const float64 o0 = v_f32_mac_b(d0, q00, R0 * G0, 0, 1, 0);
            const float64 o1 = v_f32_mac_b(d1, q11, v_f32_mac_b(d0, w01 * q01, R1 * G1, 0, 1, 0), 0, 1, 0);
            const float64 o2 = v_f32_mac_b(d2, q22, v_f32_mac_b(d1, w12 * q12, v_f32_mac_b(d0, w02 * q02, R2 * G2, 0, 1, 0), 0, 1, 0), 0, 1, 0);
            const float64 o3 = v_f32_mac_b(d3, q33, v_f32_mac_b(d2, w23 * q23, v_f32_mac_b(d1, w13 * q13, v_f32_mac_b(d0, w03 * q03, R3 * G3, 0, 1, 0), 0, 1, 0), 0, 1, 0), 0, 1, 0);
            int5 oc = {64 * vh, h, t0, 0, 0};
            v_f32_st_tnsr(oc, o, o0); oc[2] = t0 + 1; v_f32_st_tnsr(oc, o, o1);
            oc[2] = t0 + 2; v_f32_st_tnsr(oc, o, o2); oc[2] = t0 + 3; v_f32_st_tnsr(oc, o, o3);

            // S = G3 S + sum_i k_i (x) D_i, D_i = the gated d_i, one vb of it in every dual group
            const float64 D0 = d0 * w03, D1 = d1 * w13, D2 = d2 * w23, D3 = d3;
            const float128 e00 = pair(MOVDG_ALL(D0, 0, 0, 0, 0, D0), MOVDG_ALL(D0, 1, 1, 1, 1, D0)), e01 = pair(MOVDG_ALL(D0, 2, 2, 2, 2, D0), MOVDG_ALL(D0, 3, 3, 3, 3, D0));
            const float128 e10 = pair(MOVDG_ALL(D1, 0, 0, 0, 0, D1), MOVDG_ALL(D1, 1, 1, 1, 1, D1)), e11 = pair(MOVDG_ALL(D1, 2, 2, 2, 2, D1), MOVDG_ALL(D1, 3, 3, 3, 3, D1));
            const float128 e20 = pair(MOVDG_ALL(D2, 0, 0, 0, 0, D2), MOVDG_ALL(D2, 1, 1, 1, 1, D2)), e21 = pair(MOVDG_ALL(D2, 2, 2, 2, 2, D2), MOVDG_ALL(D2, 3, 3, 3, 3, D2));
            const float128 e30 = pair(MOVDG_ALL(D3, 0, 0, 0, 0, D3), MOVDG_ALL(D3, 1, 1, 1, 1, D3)), e31 = pair(MOVDG_ALL(D3, 2, 2, 2, 2, D3), MOVDG_ALL(D3, 3, 3, 3, 3, D3));
            // Software pipelined: the stores of one step and the state of the next run beside the products.
#define UPDATE(s, e_, c_) s = v_f32_mac_x2_b(e_, c_, c_, s, 0, 1, 0);
            float128 n0 = pair(S[0], S[1]), n1 = pair(S[2], S[3]), n2 = pair(S[4], S[5]), n3 = pair(S[6], S[7]);
            float64 c0 = KB[0], c4 = KB[4];
            for (int n = 0; n < 128; n += 8) {
                float128 s0 = v_f32_mul_x2_b(n0, G3, G3), s1 = v_f32_mul_x2_b(n1, G3, G3), s2 = v_f32_mul_x2_b(n2, G3, G3), s3 = v_f32_mul_x2_b(n3, G3, G3);
                const float64 c1 = KB[n + 1], c5 = KB[n + 5];
                UPDATE(s0, e00, c0) UPDATE(s1, e01, c0) UPDATE(s2, e00, c4) UPDATE(s3, e01, c4)
                const float64 c2 = KB[n + 2], c6 = KB[n + 6];
                n0.v1 = S[n + 8]; n0.v2 = S[n + 9]; n1.v1 = S[n + 10]; n1.v2 = S[n + 11];
                UPDATE(s0, e10, c1) UPDATE(s1, e11, c1) UPDATE(s2, e10, c5) UPDATE(s3, e11, c5)
                const float64 c3 = KB[n + 3], c7 = KB[n + 7];
                n2.v1 = S[n + 12]; n2.v2 = S[n + 13]; n3.v1 = S[n + 14]; n3.v2 = S[n + 15];
                UPDATE(s0, e20, c2) UPDATE(s1, e21, c2) UPDATE(s2, e20, c6) UPDATE(s3, e21, c6)
                c0 = KB[n + 8]; c4 = KB[n + 12];
                UPDATE(s0, e30, c3) UPDATE(s1, e31, c3) UPDATE(s2, e30, c7) UPDATE(s3, e31, c7)
                S[n] = s0.v1; S[n + 1] = s0.v2; S[n + 2] = s1.v1; S[n + 3] = s1.v2;
                S[n + 4] = s2.v1; S[n + 5] = s2.v2; S[n + 6] = s3.v1; S[n + 7] = s3.v2;
            }
        }
        sc[3] = 0;
        for (int p = 0; p < 16; ++p) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { sc[1] = (p * 8 + 4 * vh + (j & 3)) * 2 + (j >> 2); v_f32_st_tnsr(sc, S_out, S[p * 8 + j]); }
        }
    }
}
