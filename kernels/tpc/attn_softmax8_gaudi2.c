// gaudium_attn_softmax8: the chunk softmax with FP8 weights on 256-lane vectors. Same operands, scalars and weight order as
// attn_softmax16's -DPF8 build; the statistics have its replicated shape, with the row's reference in octaves.
//
// The scores come in 1/512 octave. An E4M3 number read as an integer is 8 (log2 + 7) up to the linear interpolation of its
// mantissa, so a score needs no exponential: z = rint(x / 64 + c), saturated to a byte, counts eighths of an octave, and
//   code = max(z - 106, z >> 2) - 30, both differences saturating at 0,
// is the weight: z - 136 while the weight is a normal number (z >= 144), then a quarter of the steps for the three octaves of
// subnormals, 0 for z < 124. From 128 on, where all but the last two codes lie, BF16 holds the integers alone, so the
// addition itself rounds z and the conversion to a byte does not round it a second time.
// Error of one weight against exp, uniform over the mantissa: 3.1 % rms (2.6 % for the nearest E4M3 number).
// s is the sum of the stored weights themselves, so a row is always divided by exactly what its values were multiplied with.
//   c = 248 - 8 n with n the least whole number of octaves that keeps the row maximum at z <= 255 (code 119, the 7/8 octave above
//   128). So weight = 1.04 x 128 x 2^(x / 512 - n), the 1.04 being the mean of the interpolation, the same for every row and page,
//   and the parts of a row over several pages differ by exact powers of two (attn_combine -DOCTAVES).
//  in0 scores bf16 {C, R, B}, in1 cursor int32 {1}, out0 P fp8 {C, R, B}, out1 stats f32 {64, 2, R, B}
//      [lane][0] = n, [lane][1] = half the sum of the row's weights.  C a multiple of 512, C <= 4096
//      Byte 2 i of a 256-key block is key i, byte 2 i + 1 key 128 + i.
//  index space 2-D: dim0 = R, dim1 = B.   scalars: T, nch, coff, pbase (key position of the node's first chunk)
// -DRING: the keys are the slots of a sliding window's ring, C == ring, and the scalars T, coff, window, ring, as attn_softmax16_ring
//      takes them; row r stands at position cursor + coff + r % T and sees the window that ends there. The arithmetic is the same.
// -DTREE, with or without -DRING: the rows of a drafted block, which need not stand one behind the other. One more input behind the cursor,
//      rows int32 {32}: rows[t] is the number of places between row t and the first one, and bit s of rows[16 + t] says whether row t sees
//      the key of row s. That key stands at cursor + s whatever its row's place is. A row sees the keys before the block as ever, and of
//      the block's own keys those of its bits. T <= 16, C <= 4096. With rows[t] = t and the bits 0 .. t a row gets the plain build's bytes.
// -DTABLE: the scores are the sums of FP8 q x FP8 K, and kv8 f32 {32} behind the cursor holds what undoes the multipliers
//      (core/kv_cache.rs, Kv8Layer::octaves): entry 16 the octaves of a score of 1, entry 17 twice the multiplier of V, for the
//      statistic [1], so that the merge divides by it. Both are powers of two, so the weights are those of the unscaled scores.
#ifdef TABLE
#include "f8_row.h"
#define UNIT8 unit8
#define UNIT unit
#define LOW -1e30f
#else
#define UNIT8 0.015625f
#define UNIT 0.001953125f
#define LOW -3.0e38f
#endif
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define F_(x_) ((float64)(x_))
#define H_(x_) ((bfloat128)(x_))
#define GRP(a_, s0_, s1_, s2_, s3_, inc_) v_f32_mov_dual_group_all_b((a_), 0xFFFFFFFF, s0_, s1_, s2_, s3_, WRA, (inc_))
#define SHF(a_, p_, inc_) v_f32_shuffle_b((a_), (p_), 0, (inc_))
#define MAX4(x_, r1_, r2_, r3_) v_bf16_max_b(v_bf16_max_b((x_), H_(r1_)), v_bf16_max_b(H_(r2_), H_(r3_)))
#define ADD4(x_, r1_, r2_, r3_) (((x_) + (r1_)) + ((r2_) + (r3_)))
// the maxima of rows A, B in the even / odd bf16 lanes
#define ROWMAX(nA0_, nA1_, nB0_, nB1_) ({ float64 _u, _v, _w; \
    const bfloat128 _p = v_bf16_max_b((nA0_), (nA1_)), _q = v_bf16_max_b((nB0_), (nB1_)); \
    const bfloat128 _e = v_bf16_shuffle_b(_q, PE, 0, _p), _o = v_bf16_shuffle_b(_p, PO, 0, _q); bfloat128 _m = v_bf16_max_b(_e, _o); \
    _m = MAX4(_m, GRP(F_(_m), 1, 2, 3, 0, _u), GRP(F_(_m), 2, 3, 0, 1, _v), GRP(F_(_m), 3, 0, 1, 2, _w)); \
    _m = MAX4(_m, SHF(F_(_m), P8, _u), SHF(F_(_m), P4, _v), SHF(F_(_m), P12, _w)); \
    MAX4(_m, SHF(F_(_m), P2, _u), SHF(F_(_m), P1, _v), SHF(F_(_m), P3, _w)); })
// the sums of rows A, B in lane groups 0, 1 / 2, 3
#define ROWSUM(a_, b_) ({ float64 _u, _v, _w; float64 _x = ((a_).v1 + (a_).v2) + ((a_).v3 + (a_).v4), _y = ((b_).v1 + (b_).v2) + ((b_).v3 + (b_).v4); \
    _x = _x + GRP(_x, 1, 2, 3, 0, _u); _y = _y + GRP(_y, 1, 2, 3, 0, _v); \
    _x = v_f32_mov_dual_group_all_b(_y, 0xFFFFFFFF, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), _x) + v_f32_mov_dual_group_all_b(_x, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), _y); \
    _x = ADD4(_x, SHF(_x, P8, _u), SHF(_x, P4, _v), SHF(_x, P12, _w)); \
    ADD4(_x, SHF(_x, P2, _u), SHF(_x, P1, _v), SHF(_x, P3, _w)); })
#define ZERO4(a_) a_.v1 = 0.f; a_.v2 = 0.f; a_.v3 = 0.f; a_.v4 = 0.f;

// c of rows A, B from their maxima cm, and their references into the statistics; a row that sees no key gets weights 0 and n = -1e30.
// The reference is read back from c, so the two agree even where BF16 cannot hold every multiple of 8 (past 256 octaves).
#define OCT(m_) v_f32_mac_b(v_f32_nearbyint_b(v_f32_mac_b((m_), UNIT, (float64)-0.875f), SW_RU), -8.f, (float64)248.f)
#define REFS(ra_, rb_, SOME_) { bfloat128 _u, _v; float128 _m = v_convert_bf16_to_f32_all_b(cm); \
    _m.v1 = OCT(_m.v1); _m.v2 = OCT(_m.v2); \
    const bfloat128 _c = v_convert_f32_to_bf16_all_b(_m, SW_RD); \
    cA = v_bf16_shuffle_b(_c, PA, 0, _u); cB = v_bf16_shuffle_b(_c, PB, 0, _v); \
    const float128 _k = v_convert_bf16_to_f32_all_b(_c); \
    float64 _s = v_f32_mac_b(_k.v1, -0.125f, (float64)31.f), _t = v_f32_mac_b(_k.v2, -0.125f, (float64)31.f); \
    if (SOME_ && NV(ra_) <= 0) { cA = LOW; _s = -1e30f; } \
    if (SOME_ && NV(rb_) <= 0) { cB = LOW; _t = -1e30f; } \
    int5 _at = {0, 0, (ra_), b, 0}, _bt = {0, 0, (rb_), b, 0}; v_f32_st_tnsr(_at, stats, _s); v_f32_st_tnsr(_bt, stats, _t); }
#ifdef TABLE
#define SUMS ROWSUM(sA, sB) * vmul
#else
#define SUMS ROWSUM(sA, sB)
#endif
#define PUTSUMS(ra_, rb_) { float64 _u, _v; const float64 _t = SUMS; int5 _at = {0, 1, (ra_), b, 0}, _bt = {0, 1, (rb_), b, 0}; \
    v_f32_st_tnsr(_at, stats, GRP(_t, 0, 0, 0, 0, _u)); v_f32_st_tnsr(_bt, stats, GRP(_t, 2, 2, 2, 2, _v)); }

__local__ bfloat128 XS[136];   // two pairs of rows of up to 4096 scores; a pair's last block looks 8 vectors ahead
#define XA (XS)
#define XB (XS + 64)

// One 512-key block of a pair of rows. The staged scores of the block arrive in registers (p0 .. p3 of row A, p4 .. p7 of row B,
// loaded by the block before), and the steps of the four weight vectors go side by side, so that no step waits for its operand.
#define TAKE(X_, j_) { const int q_ = (j_) >> 7; p0 = X_[q_]; p1 = X_[q_ + 1]; p2 = X_[q_ + 2]; p3 = X_[q_ + 3]; \
    p4 = X_[q_ + 32]; p5 = X_[q_ + 33]; p6 = X_[q_ + 34]; p7 = X_[q_ + 35]; }
#define EXPS(ra_, rb_, j_) \
    bfloat256 z0, z1, z2, z3; \
    z0.v1 = v_bf16_madd_b(p0, UNIT8, cA); z0.v2 = v_bf16_madd_b(p1, UNIT8, cA); \
    z1.v1 = v_bf16_madd_b(p2, UNIT8, cA); z1.v2 = v_bf16_madd_b(p3, UNIT8, cA); \
    z2.v1 = v_bf16_madd_b(p4, UNIT8, cB); z2.v2 = v_bf16_madd_b(p5, UNIT8, cB); \
    z3.v1 = v_bf16_madd_b(p6, UNIT8, cB); z3.v2 = v_bf16_madd_b(p7, UNIT8, cB);
#define CODES(ra_, rb_, j_) { \
    const uchar256 y0 = v_convert_bf16_to_u8_all_b(z0, SW_RHNE), y1 = v_convert_bf16_to_u8_all_b(z1, SW_RHNE); \
    const uchar256 y2 = v_convert_bf16_to_u8_all_b(z2, SW_RHNE), y3 = v_convert_bf16_to_u8_all_b(z3, SW_RHNE); \
    const uchar256 a0 = v_u8_sub_b(y0, 106, SW_SAT), a1 = v_u8_sub_b(y1, 106, SW_SAT), a2 = v_u8_sub_b(y2, 106, SW_SAT), a3 = v_u8_sub_b(y3, 106, SW_SAT); \
    const uchar256 b0 = v_u8_shr_b(y0, 2), b1 = v_u8_shr_b(y1, 2), b2 = v_u8_shr_b(y2, 2), b3 = v_u8_shr_b(y3, 2); \
    const uchar256 m0 = v_u8_max_b(a0, b0), m1 = v_u8_max_b(a1, b1), m2 = v_u8_max_b(a2, b2), m3 = v_u8_max_b(a3, b3); \
    const minifloat256 e0 = (minifloat256)v_u8_sub_b(m0, 30, SW_SAT), e1 = (minifloat256)v_u8_sub_b(m1, 30, SW_SAT); \
    const minifloat256 e2 = (minifloat256)v_u8_sub_b(m2, 30, SW_SAT), e3 = (minifloat256)v_u8_sub_b(m3, 30, SW_SAT); \
    int5 oa_ = {(j_), (ra_), b, 0, 0}, ob_ = {(j_), (rb_), b, 0, 0}, oc_ = {(j_) + 256, (ra_), b, 0, 0}, od_ = {(j_) + 256, (rb_), b, 0, 0}; \
    v_f8_st_tnsr(oa_, P, e0); v_f8_st_tnsr(oc_, P, e1); v_f8_st_tnsr(ob_, P, e2); v_f8_st_tnsr(od_, P, e3); \
    sA = v_f8_mac_acc32_b(e0, hf, sA); sB = v_f8_mac_acc32_b(e2, hf, sB); sA = v_f8_mac_acc32_b(e1, hf, sA); sB = v_f8_mac_acc32_b(e3, hf, sB); }
#define ALL(y_, j_, n_) (y_)
#define SEEN(y_, j_, n_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)(v##n_ - (j_)), (short128)(y_), none))
// slot s of the window ring holds the key d = s - lo (mod ring) places after the row's first visible one
#define RINGS(y_, j_, n_) RINGS_(y_, j_, n_, none)
#define RINGS_(y_, j_, n_, else_) ({ const short128 _d = lane + (short)((j_) - lo##n_); \
    (bfloat128)v_i16_sel_less_i16_b(v_i16_sel_less_i16_b(_d, (short)0, _d + (short)ring, _d), (short)v##n_, (short128)(y_), else_); })
#ifdef TREE
// A drafted block: the keys before it are seen as above (v counts those alone), and its own keys by the row's bits m.
// E: the bit of each key of the block, 0 for every other key.
__local__ short128 E[32];
#define ROWAT(i_) s_i32_ld_g((__global__ int*)gen_addr(((int5){(i_), 0, 0, 0, 0}), rows))
#define SEES(r_) ROWAT(16 + (r_) % T)
#define OWN(y_, j_, n_) v_i16_sel_neq_i16_b(v_i16_and_b(E[(j_) >> 7], (short)m##n_), (short)0, (short128)(y_), none)
#define TREES(y_, j_, n_) ({ const bfloat128 _y = (y_); (bfloat128)v_i16_sel_less_i16_b(lane, (short)(old - (j_)), (short128)_y, OWN(_y, j_, n_)); })
#define TREERINGS(y_, j_, n_) ({ const bfloat128 _y = (y_); RINGS_(_y, j_, n_, OWN(_y, j_, n_)); })
// (a shift by a place outside the block would wrap around, so its lane is cleared)
#define BITS(at_, wrap_) for (int j = 0; j < C; j += 128) { short128 _d = lane + (short)(j - (at_)); \
    if (wrap_) _d = v_i16_sel_less_i16_b(_d, (short)0, _d + (short)(wrap_), _d); \
    const short128 _in = v_i16_and_b(_d, (short)15); E[j >> 7] = v_i16_sel_eq_i16_b(_in, _d, v_i16_shl_b((short128)1, _in), (short128)0); }
#endif
// ... and the same block of the next pair on its way from the scores to the staging X_ and the row maxima
#define READ(j_, M_) int5 ia_ = {(j_), iA, b, 0, 0}, ib_ = {(j_), iB, b, 0, 0}; \
    const bfloat128 x0 = M_(v_bf16_ld_tnsr_b(ia_, scores), (j_), A), x4 = M_(v_bf16_ld_tnsr_b(ib_, scores), (j_), B); ia_[0] = (j_) + 128; ib_[0] = (j_) + 128; \
    const bfloat128 x1 = M_(v_bf16_ld_tnsr_b(ia_, scores), (j_) + 128, A), x5 = M_(v_bf16_ld_tnsr_b(ib_, scores), (j_) + 128, B); ia_[0] = (j_) + 256; ib_[0] = (j_) + 256; \
    const bfloat128 x2 = M_(v_bf16_ld_tnsr_b(ia_, scores), (j_) + 256, A), x6 = M_(v_bf16_ld_tnsr_b(ib_, scores), (j_) + 256, B); ia_[0] = (j_) + 384; ib_[0] = (j_) + 384; \
    const bfloat128 x3 = M_(v_bf16_ld_tnsr_b(ia_, scores), (j_) + 384, A), x7 = M_(v_bf16_ld_tnsr_b(ib_, scores), (j_) + 384, B);
#define MAXS(X_, j_) { const int q_ = (j_) >> 7; \
    X_[q_] = x0; X_[q_ + 1] = x1; X_[q_ + 2] = x2; X_[q_ + 3] = x3; X_[q_ + 32] = x4; X_[q_ + 33] = x5; X_[q_ + 34] = x6; X_[q_ + 35] = x7; \
    nA0 = v_bf16_max_b(nA0, x0); nA1 = v_bf16_max_b(nA1, x1); nB0 = v_bf16_max_b(nB0, x4); nB1 = v_bf16_max_b(nB1, x5); \
    nA0 = v_bf16_max_b(nA0, x2); nA1 = v_bf16_max_b(nA1, x3); nB0 = v_bf16_max_b(nB0, x6); nB1 = v_bf16_max_b(nB1, x7); }

// Rows row, row + 1 leave XE while rows next, next + 1 enter XL. A row's visible keys: nv(r).
#if defined(RING) && defined(TREE)
#define NV(r_) 1
#define VISIBLE const int hA_ = s_i32_max(cur + ROWAT(iA % T) - window + 1, 0), hB_ = s_i32_max(cur + ROWAT(iB % T) - window + 1, 0); \
    const int loA = hA_ % ring, loB = hB_ % ring, vA = cur - hA_, vB = cur - hB_, mA = SEES(iA), mB = SEES(iB);
#elif defined(TREE)
#define NV(r_) (old + ((SEES(r_) & here) != 0))
#define VISIBLE const int mA = SEES(iA), mB = SEES(iB);
#elif defined(RING)
#define NV(r_) 1
#define VISIBLE const int qA_ = cur + (iA % T), qB_ = cur + (iB % T); \
    const int hA_ = s_i32_max(qA_ - window + 1, 0), hB_ = s_i32_max(qB_ - window + 1, 0); \
    const int loA = hA_ % ring, loB = hB_ % ring, vA = qA_ - hA_ + 1, vB = qB_ - hB_ + 1;
#else
#define NV(r_) (cur + ((r_) % T) + 1 - base)
#define VISIBLE const int vA = clip(NV(iA)), vB = clip(NV(iB));
#endif
#define ALL_SOME 0
#define SEEN_SOME 1
#define RINGS_SOME 0
#define TREES_SOME 1
#define TREERINGS_SOME 0
#define FRESH nA0 = low; nA1 = low; nB0 = low; nB1 = low; ZERO4(sA) ZERO4(sB)
// The last block of a pair shares its code with the reductions, the next pair's references and that pair's first staged block.
#define PAIR(XE, XL, M_) { \
    const int iA = row + 2, iB = row + 3; VISIBLE \
    int j = 0; \
    for (; j < C - 512; j += 512) { EXPS(row, row + 1, j) READ(j, M_) CODES(row, row + 1, j) TAKE(XE, j + 512) MAXS(XL, j) } \
    { const int e_ = C - 512; READ(e_, M_) MAXS(XL, e_) EXPS(row, row + 1, e_) CODES(row, row + 1, e_) } \
    cm = ROWMAX(nA0, nA1, nB0, nB1); \
    REFS(iA, iB, M_##_SOME) \
    PUTSUMS(row, row + 1) \
    TAKE(XL, 0) FRESH row += 2; }
#define FIRST(M_) { const int iA = row, iB = row + 1 < row1 ? row + 1 : row; VISIBLE \
    FRESH \
    for (int j = 0; j < C; j += 512) { READ(j, M_) MAXS(XA, j) } \
    cm = ROWMAX(nA0, nA1, nB0, nB1); REFS(iA, iB, M_##_SOME) TAKE(XA, 0) FRESH }
#define LAST(XE) { const int rb = row + 1 < row1 ? row + 1 : row; \
    for (int j = 0; j < C; j += 512) { EXPS(row, rb, j) CODES(row, rb, j) TAKE(XE, j + 512) } \
    PUTSUMS(row, rb) }
// An odd last row is its own partner: both write the same weights and statistics.
#ifdef TREE
// (its code once, so that the two sweeps stay below 64 KiB)
#define SWEEP(M_) { int odd; \
    for (;;) { \
        FIRST(M_) odd = 0; \
        for (;;) { \
            if (row + 3 >= row1) break; \
            PAIR(XA, XB, M_) \
            if (row + 3 >= row1) { odd = 1; break; } \
            PAIR(XB, XA, M_) } \
        if (odd) { LAST(XB) } else { LAST(XA) } \
        if (row + 2 >= row1) break; \
        row += 2; } }
#else
#define SWEEP(M_) { FIRST(M_) int odd = 0; \
    for (;;) { \
        if (row + 3 >= row1) break; \
        PAIR(XA, XB, M_) \
        if (row + 3 >= row1) { odd = 1; break; } \
        PAIR(XB, XA, M_) } \
    if (row + 2 < row1) { \
        if (odd) { LAST(XB) } else { LAST(XA) } \
        row += 2; odd = 0; FIRST(M_) } \
    if (odd) { LAST(XB) } else { LAST(XA) } }
#endif

#if defined(RING) && defined(TREE)
void main(tensor scores, tensor cursor, tensor rows, tensor P, tensor stats, int T, int coff, int window, int ring)
#elif defined(TREE)
void main(tensor scores, tensor cursor, tensor rows, tensor P, tensor stats, int T, int nch, int coff, int pbase)
#elif defined(RING)
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int coff, int window, int ring)
#elif defined(TABLE)
void main(tensor scores, tensor cursor, tensor kv8, tensor P, tensor stats, int T, int nch, int coff, int pbase)
#else
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int nch, int coff, int pbase)
#endif
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size();
    if (isz[0] <= 0) return;
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 h32 = lid8 & 32, q7 = ((lid8 >> 2) & 7) | h32 | 128, q16 = ((lid8 >> 1) & 15) | h32 | ((lid8 << 6) & 128);
    const uchar256 PE = q16 ^ 1, PO = q16 ^ 129, P8 = q7 ^ 32, P4 = q7 ^ 4, P12 = q7 ^ 36, P2 = q7 ^ 2, P1 = q7 ^ 1, P3 = q7 ^ 3;
    const uchar256 PA = ((lid8 >> 1) & 14) | h32 | 128, PB = PA | 1;
    const short128 lane = (short128)read_lane_id_2b_b();
    const bfloat128 low = LOW;
    const short128 none = (short128)low;
    const minifloat256 hf = (minifloat256)(uchar256)0x30;   // 0.5
    const int C = get_dim_size(scores, 0);
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int row1 = idx[0] + isz[0];
#ifdef TABLE
    const float unit = KV8_AT(KV8_SCORE, kv8), vmul = KV8_AT(KV8_STATS, kv8);
    const bfloat128 unit8 = 8.f * unit;
#endif
#ifndef RING
    const int G = get_dim_size(scores, 2) / nch;
#endif
#define clip(n_) s_i32_max(s_i32_min((n_), C), 0)
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
        int row = idx[0];
        bfloat128 nA0, nA1, nB0, nB1, cm, cA, cB, p0, p1, p2, p3, p4, p5, p6, p7;
        float256 sA, sB;
#if defined(RING) && defined(TREE)
        BITS(cur % ring, ring)
        SWEEP(TREERINGS)
#elif defined(TREE)
        // at: the column of the block's first key, old: the page's keys before the block, here: the block's keys that lie in the page
        const int base = pbase + (b / G) * C, at = s_i32_max(s_i32_min(cur - base, C), -16), old = s_i32_max(at, 0);
        const int from = s_i32_max(-at, 0), to = s_i32_max(s_i32_min(C - at, 16), 0), here = (1 << to) - (1 << s_i32_min(from, to));
        if (old >= C) SWEEP(ALL) else { BITS(at, 0) SWEEP(TREES) }
#elif defined(RING)
        SWEEP(RINGS)
#else
        const int base = pbase + (b / G) * C;
        if (cur + 1 - base >= C) SWEEP(ALL) else SWEEP(SEEN)
#endif
    }
}
