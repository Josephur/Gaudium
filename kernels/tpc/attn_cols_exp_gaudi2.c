// attn_cols_exp: turn one block of attention scores into unnormalised attention weights, in place, with the KEYS as rows.
// The score product writes S^T: one row of R scores per key, a query row per vector lane, in units of 1/512 octave (the queries
// carry the factor 512 log2 e times the model's score scale). This kernel stores 2^(s / 512) over every score a row may see
// and 0 over every other one. Nothing is reduced across lanes: no row maximum is subtracted; each lane only adds up its own weights.
//  - The reference is fixed, so use it only for a model whose scores are bounded: |s| below 2^15 units (64 octaves) keeps every
//    weight a normal bf16 number. Scores beyond saturate at 2^+-64. Partial value products of different blocks then add up
//    without a rescale.
//  - The row sums are taken here, in f32: every box adds the weights it wrote, one sum per row, and stores them as its own
//    row of `sums`. The value product (V^T x P^T) then needs no extra row of ones, and a 128-channel head stays within
//    one 128-row block of the matrix engines. The consumer adds the boxes' rows.
// 2^(f / 512) is the quadratic of attn_softmax16 (max error 0.51 %, rms 0.23 % against 0.17 % for the correctly rounded value).
//  in0 cursor int32 {N}: [0] = the tile's first row position
//  in1 origin int32 {N}: [0] = the position of the program's key 0 (keys in position order; not read for ring keys)
//  out0 s bf16 {R, U}: read and rewritten, R a multiple of 128. Row j holds the scores of the program's key koff + j; with
//                      perm, of the key whose interleaved place in its 128-key block is koff + j (place ((k & 63) << 1) |
//                      (k >> 6 & 1) holds key k).
//  out1 sums f32 {live_R, NB}: live_R <= R, a multiple of 128; only rows 0..live_R - 1 are weighed and summed. Row n holds,
//                      for each live query row, the sum of the weights written over keys n * ksplit ..
//                      (n + 1) * ksplit - 1. Within each 128 rows the even rows come first, then the odd ones (the order
//                      of the two f32 halves of a bf16 vector).
// index space {U}: keys. Box n must be the keys n * ksplit .. (n + 1) * ksplit - 1 (the last one may be shorter).
// scalars: T      rows per token block: row r is token r % T of the block (a power of two)
//          t0     the block's first token in the tile
//          koff   the program's key (or ring slot) in row 0
//          window 0 = causal only; W = a row also sees no key older than W - 1 positions (at most 16384)
//          ring   0 = keys in position order; N = row index is the ring slot, position % N
//          tile   rows of the tile (ring keys: its last position selects what each slot holds)
//          perm   keys interleaved within 128-key blocks as above
//          ksplit keys per box
// A box works one 128-row strip at a time, down its keys, so that one f32 accumulator pair holds the strip's sums. Keys are
// taken eight at a time, software-pipelined: the eight loads of the next group share a basic block with the eight
// exponentials of this one (a store to the tensor may not pass a later load of it, so the loads of the next group are
// written first). A block that only some rows see keeps that pipeline when T is at most 128 (one lane mask a key); with
// longer token blocks it takes one vector at a time. In a block away from the ring's seam the masks need no scalar
// work a key: two compares of the lane tokens against a running d.
#include "attn_softmax16_coeffs.h"
#define COLS_EXP(x_) ({ const short128 _t = v_convert_bf16_to_i16_b((x_), SW_RHNE); \
    const bfloat128 _f = v_convert_i16_to_bf16_b(v_i16_and_b(_t, (short128)511), SW_RHNE); \
    bfloat128 _q = v_bf16_madd_b(_f, (bfloat128)S16_Q2, (bfloat128)S16_Q1); \
    _q = v_bf16_madd_b(_q, _f, (bfloat128)1.0f); \
    v_bf16_form_fp_num_ie_b((char256)v_i16_ash_b(_t, (char256)-9), _q, _q, SW_ADD_BIAS); })
#define COLS_MASK(x_, m_) ((bfloat128)v_i16_and_b((short128)(x_), (m_)))
// Eight consecutive keys of one strip.
#define COLS_LD8(v_, c_) { int5 _c = c_; \
    v_##0 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; v_##1 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; \
    v_##2 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; v_##3 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; \
    v_##4 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; v_##5 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; \
    v_##6 = v_bf16_ld_tnsr_b(_c, s); ++_c[1]; v_##7 = v_bf16_ld_tnsr_b(_c, s); }
#ifdef EXP_SPLIT_OUT
#define COLS_OUT p
#else
#define COLS_OUT s
#endif
#define COLS_ST8(v_, c_) { int5 _c = c_; \
    v_bf16_st_tnsr(_c, COLS_OUT, v_##0); ++_c[1]; v_bf16_st_tnsr(_c, COLS_OUT, v_##1); ++_c[1]; \
    v_bf16_st_tnsr(_c, COLS_OUT, v_##2); ++_c[1]; v_bf16_st_tnsr(_c, COLS_OUT, v_##3); ++_c[1]; \
    v_bf16_st_tnsr(_c, COLS_OUT, v_##4); ++_c[1]; v_bf16_st_tnsr(_c, COLS_OUT, v_##5); ++_c[1]; \
    v_bf16_st_tnsr(_c, COLS_OUT, v_##6); ++_c[1]; v_bf16_st_tnsr(_c, COLS_OUT, v_##7); }
// One instruction adds a vector of weights to the f32 accumulator pair (MAC with a 32-bit accumulator, times one).
#define COLS_ADD(v_) { acc = v_bf16_mac_acc32_b((v_), 1.0f, acc, 0, 1, 0); }
// The weights of a key whose first seeing token sits d_ positions into the block: zero below d_ and from d_ + window on.
#define COLS_CUT(e_, d_) ({ const int _d = (d_); \
    short128 _m = v_i16_sel_less_i16_b(tok, (short128)(short)_d, zero, (short128)(e_)); \
    _m = v_i16_sel_less_i16_b(tok, (short128)(short)(_d + wadd), _m, zero); (bfloat128)_m; })
#define COLS_ADDB(v_) { accb = v_bf16_mac_acc32_b((v_), 1.0f, accb, 0, 1, 0); }
#define COLS_ADD8(v_) COLS_ADD(v_##0) COLS_ADDB(v_##1) COLS_ADD(v_##2) COLS_ADDB(v_##3) \
    COLS_ADD(v_##4) COLS_ADDB(v_##5) COLS_ADD(v_##6) COLS_ADDB(v_##7)

#ifdef EXP_SPLIT_OUT
void main(tensor cursor, tensor origin, tensor s, tensor p, tensor sums, int T, int t0, int koff, int window, int ring, int tile, int perm, int ksplit)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int R = get_dim_size(p, 0);
#else
void main(tensor cursor, tensor origin, tensor s, tensor sums, int T, int t0, int koff, int window, int ring, int tile, int perm, int ksplit)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int R = get_dim_size(s, 0);
#endif
    // c0: ring keys, the tile's first row position; else that position relative to the program's key 0.
    int c0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    if (!ring) c0 -= s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), origin));
    const short128 lane = (short128)read_lane_id_2b_b();
    const short128 zero = 0;
    const bfloat128 zb = 0.f;
    // Ring keys: slot x holds position last - es + x, or one ring earlier when x lies beyond the last position's slot.
    const int last = c0 + tile - 1;
    const int es = ring ? last % ring : 0;
    const int jend = idx[0] + isz[0];
    // No window: every token of a block of at most 128 sits below d + 16384 (d is above -256 in a block some rows see).
    const int wadd = window ? window : 16384;
    const int dinc = perm ? 1 : 2;
    const int box = idx[0] / ksplit;
    // d(k): the first token of the block that sees key k sits d positions after the block's first row.
#define COLS_D(k_) (ring ? ({ const int _p = last - es + (k_) - ((k_) > es ? ring : 0); _p < 0 ? T : _p - c0 - t0; }) : (k_) - c0 - t0)
    // The lane mask of key row q: tokens lo .. hi - 1 of the block see it.
#define COLS_KEY_MASK(m_, q_) short128 m_; { int _k = koff + (q_); \
        if (perm) _k = (_k & ~127) | ((_k & 127) >> 1) | ((_k & 1) << 6); \
        const int _d = COLS_D(_k); \
        const int _lo = _d > T ? T : (_d > 0 ? _d : 0); \
        const int _hw = _d + window; \
        const int _hi = (window && _hw < T) ? (_hw > 0 ? _hw : 0) : T; \
        m_ = v_i16_sel_less_i16_b(tok, (short128)(short)_hi, (short128)(short)-1, zero); \
        m_ = v_i16_sel_less_i16_b(tok, (short128)(short)_lo, zero, m_); }

    for (int rb = 0; rb < R; rb += 128) {
        float128 acc, accb;
        acc.v1 = 0.f;
        acc.v2 = 0.f;
        accb.v1 = 0.f;
        accb.v2 = 0.f;
        // The token of a lane: the same for every key of the strip.
        const short128 tok = v_i16_and_b(v_i16_add_b(lane, (short128)(short)rb), (short128)(short)(T - 1));
        for (int j = idx[0]; j < jend;) {
            // The rest of this 128-key block: interleaving stays inside it, so its first and last key bound every position.
            const int b0 = (koff + j) & ~127;
            int je = b0 + 128 - koff;
            if (je > jend) je = jend;
            int whole = 0;   // 1: every row sees every key of the block, 2: no row sees any
            // The ring's seam (the newest key and, after it, the oldest) is not in this block: d grows by one a key.
            const int plain = !ring || es < b0 || es >= b0 + 127;
            if (plain) {
                const int dmin = COLS_D(b0), dmax = COLS_D(b0 + 127);
                if (dmin <= dmax) {
                    if (dmax <= 0 && (!window || dmin + window >= T)) whole = 1;
                    else if (dmin >= T || (window && dmax + window <= 0)) whole = 2;
                }
            }
            int q = j;
            if (whole == 2) {
                for (; q < je; ++q) v_bf16_st_tnsr(((int5){rb, q, 0, 0, 0}), COLS_OUT, zb);
            } else if (whole == 1) {
                if (q + 8 <= je) {
                    bfloat128 x0, x1, x2, x3, x4, x5, x6, x7, n0, n1, n2, n3, n4, n5, n6, n7;
                    COLS_LD8(x, ((int5){rb, q, 0, 0, 0}))
                    for (; q + 8 <= je; q += 8) {
                        // The last group loads itself again: nothing reads that copy.
                        COLS_LD8(n, ((int5){rb, q + 16 <= je ? q + 8 : q, 0, 0, 0}))
                        x0 = COLS_EXP(x0); x1 = COLS_EXP(x1); x2 = COLS_EXP(x2); x3 = COLS_EXP(x3);
                        x4 = COLS_EXP(x4); x5 = COLS_EXP(x5); x6 = COLS_EXP(x6); x7 = COLS_EXP(x7);
                        COLS_ST8(x, ((int5){rb, q, 0, 0, 0}))
                        COLS_ADD8(x)
                        x0 = n0; x1 = n1; x2 = n2; x3 = n3; x4 = n4; x5 = n5; x6 = n6; x7 = n7;
                    }
                }
                for (; q < je; ++q) {
                    const int5 c = {rb, q, 0, 0, 0};
                    const bfloat128 x = COLS_EXP(v_bf16_ld_tnsr_b(c, s));
                    v_bf16_st_tnsr(c, COLS_OUT, x);
                    COLS_ADD(x)
                }
            } else if (T <= 128 && plain) {
                // Two places apart is one key on (interleaved), or two: the group's d follow from its first two.
                if (q + 8 <= je) {
                    bfloat128 x0, x1, x2, x3, x4, x5, x6, x7, n0, n1, n2, n3, n4, n5, n6, n7;
                    COLS_LD8(x, ((int5){rb, q, 0, 0, 0}))
                    int ka = koff + q, kb = koff + q + 1;
                    if (perm) { ka = (ka & ~127) | ((ka & 127) >> 1) | ((ka & 1) << 6); kb = (kb & ~127) | ((kb & 127) >> 1) | ((kb & 1) << 6); }
                    int da = COLS_D(ka), db = COLS_D(kb);
                    for (; q + 8 <= je; q += 8) {
                        COLS_LD8(n, ((int5){rb, q + 16 <= je ? q + 8 : q, 0, 0, 0}))
                        x0 = COLS_CUT(COLS_EXP(x0), da);            x1 = COLS_CUT(COLS_EXP(x1), db);
                        x2 = COLS_CUT(COLS_EXP(x2), da + dinc);     x3 = COLS_CUT(COLS_EXP(x3), db + dinc);
                        x4 = COLS_CUT(COLS_EXP(x4), da + 2 * dinc); x5 = COLS_CUT(COLS_EXP(x5), db + 2 * dinc);
                        x6 = COLS_CUT(COLS_EXP(x6), da + 3 * dinc); x7 = COLS_CUT(COLS_EXP(x7), db + 3 * dinc);
                        COLS_ST8(x, ((int5){rb, q, 0, 0, 0}))
                        COLS_ADD8(x)
                        x0 = n0; x1 = n1; x2 = n2; x3 = n3; x4 = n4; x5 = n5; x6 = n6; x7 = n7;
                        da += 4 * dinc; db += 4 * dinc;
                    }
                }
                for (; q < je; ++q) {
                    const int5 c = {rb, q, 0, 0, 0};
                    COLS_KEY_MASK(m, q)
                    const bfloat128 x = COLS_MASK(COLS_EXP(v_bf16_ld_tnsr_b(c, s)), m);
                    v_bf16_st_tnsr(c, COLS_OUT, x);
                    COLS_ADD(x)
                }
            } else if (T <= 128) {
                if (q + 8 <= je) {
                    bfloat128 x0, x1, x2, x3, x4, x5, x6, x7, n0, n1, n2, n3, n4, n5, n6, n7;
                    COLS_LD8(x, ((int5){rb, q, 0, 0, 0}))
                    for (; q + 8 <= je; q += 8) {
                        COLS_KEY_MASK(m0, q) COLS_KEY_MASK(m1, q + 1) COLS_KEY_MASK(m2, q + 2) COLS_KEY_MASK(m3, q + 3)
                        COLS_KEY_MASK(m4, q + 4) COLS_KEY_MASK(m5, q + 5) COLS_KEY_MASK(m6, q + 6) COLS_KEY_MASK(m7, q + 7)
                        COLS_LD8(n, ((int5){rb, q + 16 <= je ? q + 8 : q, 0, 0, 0}))
                        x0 = COLS_MASK(COLS_EXP(x0), m0); x1 = COLS_MASK(COLS_EXP(x1), m1);
                        x2 = COLS_MASK(COLS_EXP(x2), m2); x3 = COLS_MASK(COLS_EXP(x3), m3);
                        x4 = COLS_MASK(COLS_EXP(x4), m4); x5 = COLS_MASK(COLS_EXP(x5), m5);
                        x6 = COLS_MASK(COLS_EXP(x6), m6); x7 = COLS_MASK(COLS_EXP(x7), m7);
                        COLS_ST8(x, ((int5){rb, q, 0, 0, 0}))
                        COLS_ADD8(x)
                        x0 = n0; x1 = n1; x2 = n2; x3 = n3; x4 = n4; x5 = n5; x6 = n6; x7 = n7;
                    }
                }
                for (; q < je; ++q) {
                    const int5 c = {rb, q, 0, 0, 0};
                    COLS_KEY_MASK(m, q)
                    const bfloat128 x = COLS_MASK(COLS_EXP(v_bf16_ld_tnsr_b(c, s)), m);
                    v_bf16_st_tnsr(c, COLS_OUT, x);
                    COLS_ADD(x)
                }
            } else {
                // Token blocks longer than a vector: lo and hi are not clamped to the strip, the lane tokens are.
                for (; q < je; ++q) {
                    int k = koff + q;
                    if (perm) k = (k & ~127) | ((k & 127) >> 1) | ((k & 1) << 6);
                    const int d = COLS_D(k);
                    const int lo = d > 0 ? d : 0;
                    const int hi = (window && d + window < T) ? d + window : T;
                    const int5 c = {rb, q, 0, 0, 0};
                    if (lo >= hi) {
                        v_bf16_st_tnsr(c, COLS_OUT, zb);
                        continue;
                    }
                    const short128 e = (short128)COLS_EXP(v_bf16_ld_tnsr_b(c, s));
                    short128 m = v_i16_sel_less_i16_b(tok, (short128)(short)hi, e, zero);
                    m = v_i16_sel_less_i16_b(tok, (short128)(short)lo, zero, m);
                    const bfloat128 x = (bfloat128)m;
                    v_bf16_st_tnsr(c, COLS_OUT, x);
                    COLS_ADD(x)
                }
            }
            j = je;
        }
        acc = v_f32_add_x2_b(acc, accb.v1, accb.v2);
        v_f32_st_tnsr(((int5){rb, box, 0, 0, 0}), sums, acc.v1);
        v_f32_st_tnsr(((int5){rb + 64, box, 0, 0, 0}), sums, acc.v2);
    }
}
