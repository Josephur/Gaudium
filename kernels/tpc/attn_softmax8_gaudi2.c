// gaudium_attn_softmax8: the chunk softmax with FP8 weights on 256-lane vectors. Same operands, scalars and weight order as
// attn_softmax16's -DPF8 build; the statistics have its replicated shape, with the row's reference in octaves.
//
// The scores come in 1/512 octave. An E4M3 number read as an integer is y = 8 (log2 + 7) up to the linear interpolation of its
// mantissa, so a score needs no exponential: y = rint(x / 64 - 8 n + 112) is the weight's code from the smallest normal number,
// code 8, on, whatever the key's position. The kernel adds 128 more: BF16 holds whole numbers alone from there to 256, so for every
// y from 0 on the addition itself rounds, once, and the conversion to a byte does not round again. (Below 0 the sum is rounded to
// eight bits first.) Below code 8 the format counts in steps of 2^-9, while y goes on in eighths of an octave: with z = y - 8 < 0 a
// weight is w = (8 + z mod 8) 2^(z div 8) steps. A key stores whole steps, and still the small weights have to add up to what they
// should, whatever the scores are: thousands of equal ones under one large weight are a good part of a row. So a key stores
// floor(V + u), V from a table over z and u a threshold of the key position k.
//   A shuffle has 32 entries, and a long row needs 100 values of z. The keys share them: k mod 512 < 256 (FINE) have an entry for
//   every z from -32 on; the others (DEEP) have one for four z in a row, from -128 on, where the four groups g = k / 32 mod 4 look
//   up z + g, so that no value of z goes unseen. FINE holds the rest of what DEEP cannot: the mean of V over 512 keys is w for every
//   z from -88 on, and within 0.0015 steps of it below.
//   u = ((90 - 72 g + 32 b) mod 256) / 256 (FINE) and ((227 + 56 g + 160 b) mod 256) / 256 (DEEP), b = k / 512 the block: in a page
//   of 4096 keys an entry meets 32 thresholds 1/32 step apart. The constants are the best of a search over one large weight above
//   equal small ones of any size: a whole page has their sum right within 0.1 % of the row, a window's ring or the first keys of a
//   page within 0.4 %. A page has its own n, so this holds for a row of any number of pages.
//   u depends on k mod 4096 alone, so a key has the same weight in every tile, block size and lane, also where one path counts the
//   positions from the start of a chunk of several pages and another from the start of the context.
//   The conversion to a byte ends at y = -128. FINE takes z = -32 for whatever lies below it, DEEP z + g = -128: the entries there are 0.
//   n is the least whole number of octaves that keeps the row maximum at code 119 or below: 240, the largest number the format has
//   here. So weight = 1.04 x 128 x 2^(x / 512 - n), the 1.04 being the mean of the interpolation, the same for every row and page,
//   and the parts of a row over several pages differ by exact powers of two (attn_combine -DOCTAVES).
// Error of one normal weight against exp, uniform over the mantissa: 3.1 % rms (2.6 % for the nearest E4M3 number).
// s is the sum of the stored weights themselves, so a row is always divided by exactly what its values were multiplied with.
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
#define UNIT unit
#define LOW -1e30f
#else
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

// d = 240 - 8 n of rows A, B from their maxima cm, and their references into the statistics; a row that sees no key gets weights 0
// and n = -1e30.
// The reference is read back from d, so the two agree even where BF16 cannot hold every multiple of 8 (past 226 octaves).
#define OCT(m_) v_f32_mac_b(v_f32_nearbyint_b(v_f32_mac_b((m_), UNIT, (float64)-0.875f), SW_RU), -8.f, (float64)240.f)
#define REFS(ra_, rb_, SOME_) { bfloat128 _u, _v; float128 _m = v_convert_bf16_to_f32_all_b(cm); \
    _m.v1 = OCT(_m.v1); _m.v2 = OCT(_m.v2); \
    const bfloat128 _d = v_convert_f32_to_bf16_all_b(_m, SW_RD); \
    dA = v_bf16_shuffle_b(_d, PA, 0, _u); dB = v_bf16_shuffle_b(_d, PB, 0, _v); \
    const float128 _k = v_convert_bf16_to_f32_all_b(_d); \
    float64 _s = v_f32_mac_b(_k.v1, -0.125f, (float64)30.f), _t = v_f32_mac_b(_k.v2, -0.125f, (float64)30.f); \
    if (SOME_ && NV(ra_) <= 0) { dA = LOW; _s = -1e30f; } \
    if (SOME_ && NV(rb_) <= 0) { dB = LOW; _t = -1e30f; } \
    int5 _at = {0, 0, (ra_), b, 0}, _bt = {0, 0, (rb_), b, 0}; v_f32_st_tnsr(_at, stats, _s); v_f32_st_tnsr(_bt, stats, _t); }
#ifdef TABLE
#define STAT(s_) ((s_) * vmul)
#else
#define STAT(s_) (s_)
#endif
#define PUTSUMS(ra_, rb_) { float64 _u, _v; const float64 _t = STAT(ROWSUM(sA, sB)); int5 _at = {0, 1, (ra_), b, 0}, _bt = {0, 1, (rb_), b, 0}; \
    v_f32_st_tnsr(_at, stats, GRP(_t, 0, 0, 0, 0, _u)); v_f32_st_tnsr(_bt, stats, GRP(_t, 2, 2, 2, 2, _v)); }

#define RV 32                  // vectors of a row of 4096 scores
__local__ bfloat128 XS[4 * RV + 8];   // two pairs of rows; a pair's last block looks 8 vectors ahead
#define XA (XS)
#define XB (XS + 2 * RV)

// One 512-key block of a pair of rows. The staged scores of the block arrive in registers (p0 .. p3 of row A, p4 .. p7 of row B,
// loaded by the block before), and the steps of the four weight vectors go side by side, so that no step waits for its operand.
#define TAKE(X_, j_) { const int q_ = (j_) >> 7; p0 = X_[q_]; p1 = X_[q_ + 1]; p2 = X_[q_ + 2]; p3 = X_[q_ + 3]; \
    p4 = X_[q_ + RV]; p5 = X_[q_ + RV + 1]; p6 = X_[q_ + RV + 2]; p7 = X_[q_ + RV + 3]; }
#define EXPS(ra_, rb_, j_) \
    bfloat256 z0, z1, z2, z3; \
    z0.v1 = v_bf16_madd_b(p0, k64, dA); z0.v2 = v_bf16_madd_b(p1, k64, dA); \
    z1.v1 = v_bf16_madd_b(p2, k64, dA); z1.v2 = v_bf16_madd_b(p3, k64, dA); \
    z2.v1 = v_bf16_madd_b(p4, k64, dB); z2.v2 = v_bf16_madd_b(p5, k64, dB); \
    z3.v1 = v_bf16_madd_b(p6, k64, dB); z3.v2 = v_bf16_madd_b(p7, k64, dB);
// ... and the weights e0 .. e3 of its four times 256 keys, of which e0 and e2 are FINE. The sum that picks an entry is negative below
// code 8 alone, which is what lets the shuffle write; the others keep y. (Bits 0 .. 4 pick the entry.
// Bit 5 picks one of the two halves of 64 bytes, in an order that depends on the neighbours, so the halves are equal.)
#define WEIGHTS(j_) \
    const uchar256 T0 = TS[(j_) >> 8], T1 = TS[((j_) >> 8) + 1]; \
    const char256 y0 = CODE(z0), y1 = CODE(z1), y2 = CODE(z2), y3 = CODE(z3); \
    const uchar256 i0 = (uchar256)v_i8_add_b(v_i8_max_b(y0, -24), -8), i1 = (uchar256)v_i8_ash_b(v_i8_add_b(y1, by, SW_SAT), -2); \
    const uchar256 i2 = (uchar256)v_i8_add_b(v_i8_max_b(y2, -24), -8), i3 = (uchar256)v_i8_ash_b(v_i8_add_b(y3, by, SW_SAT), -2); \
    const minifloat256 e0 = (minifloat256)v_u8_shuffle_b(T0, i0, 0, (uchar256)y0), e1 = (minifloat256)v_u8_shuffle_b(T1, i1, 0, (uchar256)y1); \
    const minifloat256 e2 = (minifloat256)v_u8_shuffle_b(T0, i2, 0, (uchar256)y2), e3 = (minifloat256)v_u8_shuffle_b(T1, i3, 0, (uchar256)y3);
#define CODE(z_) (char256)v_u8_xor_b(v_convert_bf16_to_u8_all_b((z_), SW_RHNE), 128)
// The rounded tables FINE, DEEP of every block of the page at hand. Entry j = 0 .. 31 is V for z = j - 32, or for z + g = 4 j - 128 ..
// 4 j - 125, as w whole steps and f / 256. In steps, FINE is j / 8 below j = 8, then (8 + j mod 8) 2^(j div 8 - 4), with 7.25, 8, 8.25
// at the end, where some of DEEP's keys have normal numbers already; and DEEP is (2 + j mod 2) 2^(j div 2 - 14) from j = 28 on, 1, 1,
// 1, 1.5 for j = 24 .. 27, and twice that power without its part below 1/256 before.
__local__ uchar256 TS[RV / 2];
#define TABLES \
    const uchar256 _j = lid8 & 31, _k = _j >> 3, _q = _j >> 1, _odd = lid8 & 1, _a = (lid8 & 7) | 8, _b = _odd | 2, _g = lid8 & 192, _h = _g >> 3; \
    const uchar256 _w = v_u8_shr_b(_a, (char256)(4 - _k)), _f = v_u8_shl_b(_a, (char256)(v_u8_max_b(_k, 1) + 4)); \
    const uchar256 wF = v_u8_sel_geq_u8_b(_j, 29, v_u8_min_b(_j - 22, 8), _w), nF = ~v_u8_sel_geq_u8_b(_j, 29, _odd << 6, _f); \
    const uchar256 _x = v_u8_max_b(v_u8_ash_b(_b, (char256)(_q - 14)), 1), _y = v_u8_sel_eq_u8_b(_j, 27, 128, 0); \
    const uchar256 wD = v_u8_sel_geq_u8_b(_j, 24, _x, 0), nD = ~v_u8_sel_geq_u8_b(_j, 24, _y, v_u8_ash_b(_b, (char256)(_q - 5))); \
    const uchar256 wF1 = wF + 1, wD1 = wD + 1, aF = 90 - (_g + _h), aD = 227 + (_g - _h);
// (they are made while the page's first pair is read, which leaves the vector unit time)
#define TURN(base_) uF = aF + (unsigned char)((base_) >> 4); uD = aD + (unsigned char)(5 * ((base_) >> 4));
#define ROUND(j_) TS[(j_) >> 8] = v_u8_sel_grt_u8_b(uF, nF, wF1, wF); TS[((j_) >> 8) + 1] = v_u8_sel_grt_u8_b(uD, nD, wD1, wD); \
    uF = uF + 32; uD = uD + 160;
#define CODES(ra_, rb_, j_) { WEIGHTS(j_) \
    int5 oa_ = {(j_), (ra_), b, 0, 0}, ob_ = {(j_), (rb_), b, 0, 0}, oc_ = {(j_) + 256, (ra_), b, 0, 0}, od_ = {(j_) + 256, (rb_), b, 0, 0}; \
    v_f8_st_tnsr(oa_, P, e0); v_f8_st_tnsr(oc_, P, e1); v_f8_st_tnsr(ob_, P, e2); v_f8_st_tnsr(od_, P, e3); \
    sA = v_f8_mac_acc32_b(e0, hf, sA); sB = v_f8_mac_acc32_b(e2, hf, sB); sA = v_f8_mac_acc32_b(e1, hf, sA); sB = v_f8_mac_acc32_b(e3, hf, sB); }
// What a row sees of vector i of the block at j; the rest is `none`. In a window's ring the hidden slots are one stretch, from slot h
// behind the row's own key on. Its slots s have (s - h) mod 65536 < n: n is its length, ring - v, or, for a stretch that goes on at
// slot 0, all that is not one of the v places before h.
#define SEEN_BLOCK(j_, n_)
#define SEEN(y_, j_, n_, i_) ((bfloat128)v_i16_sel_less_i16_b(lane, (short)(v##n_ - (j_) - 128 * (i_)), (short128)(y_), none))
#define RINGS_BLOCK(j_, n_) const short128 slot##n_ = lane + (short)((j_) - h##n_);
#define RINGS_(y_, n_, i_, else_) ((bfloat128)v_u16_sel_less_u16_b((ushort128)(slot##n_ + (short)(128 * (i_))), n##n_, (ushort128)else_, (ushort128)(y_)))
#define RINGS(y_, j_, n_, i_) RINGS_(y_, n_, i_, none)
#define HIDDEN(h_, v_) (unsigned short)(((h_) > (v_) ? 0 : ring) - (v_))
#ifdef TREE
// A drafted block: the keys before it are seen as above, and its own keys, the first of a ring's hidden slots, by the row's bits m.
// E: the bit of each key of the block, 0 for every other key.
__local__ short128 E[32];
#define ROWAT(i_) s_i32_ld_g((__global__ int*)gen_addr(((int5){(i_), 0, 0, 0, 0}), rows))
#define SEES(r_) ROWAT(16 + (r_) % T)
#define OWN(y_, j_, n_, i_) v_i16_sel_neq_i16_b(v_i16_and_b(E[((j_) >> 7) + (i_)], (short)m##n_), (short)0, (short128)(y_), none)
#define TREES_BLOCK(j_, n_)
#define TREES(y_, j_, n_, i_) ({ const bfloat128 _y = (y_); (bfloat128)v_i16_sel_less_i16_b(lane, (short)(old - (j_) - 128 * (i_)), (short128)_y, OWN(_y, j_, n_, i_)); })
#define TREERINGS_BLOCK(j_, n_) RINGS_BLOCK(j_, n_)
#define TREERINGS(y_, j_, n_, i_) ({ const bfloat128 _y = (y_); RINGS_(_y, n_, i_, OWN(_y, j_, n_, i_)); })
// (a shift by a place outside the block would wrap around, so its lane is cleared)
#define BITS(at_, wrap_) for (int j = 0; j < C; j += 128) { short128 _d = lane + (short)(j - (at_)); \
    if (wrap_) _d = v_i16_sel_less_i16_b(_d, (short)0, _d + (short)(wrap_), _d); \
    const short128 _in = v_i16_and_b(_d, (short)15); E[j >> 7] = v_i16_sel_eq_i16_b(_in, _d, v_i16_shl_b((short128)1, _in), (short128)0); }
#endif
// ... and the same block of the next pair on its way from the scores to the staging X_ and the row maxima
#define READ(j_, M_) M_##_BLOCK(j_, A) M_##_BLOCK(j_, B) int5 ia_ = {(j_), iA, b, 0, 0}, ib_ = {(j_), iB, b, 0, 0}; \
    const bfloat128 x0 = M_(v_bf16_ld_tnsr_b(ia_, scores), j_, A, 0), x4 = M_(v_bf16_ld_tnsr_b(ib_, scores), j_, B, 0); ia_[0] = (j_) + 128; ib_[0] = (j_) + 128; \
    const bfloat128 x1 = M_(v_bf16_ld_tnsr_b(ia_, scores), j_, A, 1), x5 = M_(v_bf16_ld_tnsr_b(ib_, scores), j_, B, 1); ia_[0] = (j_) + 256; ib_[0] = (j_) + 256; \
    const bfloat128 x2 = M_(v_bf16_ld_tnsr_b(ia_, scores), j_, A, 2), x6 = M_(v_bf16_ld_tnsr_b(ib_, scores), j_, B, 2); ia_[0] = (j_) + 384; ib_[0] = (j_) + 384; \
    const bfloat128 x3 = M_(v_bf16_ld_tnsr_b(ia_, scores), j_, A, 3), x7 = M_(v_bf16_ld_tnsr_b(ib_, scores), j_, B, 3);
#define MAXS(X_, j_) { const int q_ = (j_) >> 7; \
    X_[q_] = x0; X_[q_ + 1] = x1; X_[q_ + 2] = x2; X_[q_ + 3] = x3; X_[q_ + RV] = x4; X_[q_ + RV + 1] = x5; X_[q_ + RV + 2] = x6; X_[q_ + RV + 3] = x7; \
    nA0 = v_bf16_max_b(nA0, x0); nA1 = v_bf16_max_b(nA1, x1); nB0 = v_bf16_max_b(nB0, x4); nB1 = v_bf16_max_b(nB1, x5); \
    nA0 = v_bf16_max_b(nA0, x2); nA1 = v_bf16_max_b(nA1, x3); nB0 = v_bf16_max_b(nB0, x6); nB1 = v_bf16_max_b(nB1, x7); }

// Rows row, row + 1 leave XE while rows next, next + 1 enter XL. A row's visible keys: nv(r).
#if defined(RING) && defined(TREE)
#define NV(r_) 1
#define VISIBLE const int hA = cur % ring, hB = hA, mA = SEES(iA), mB = SEES(iB); \
    const int vA = s_i32_min(cur, window - 1 - ROWAT(iA % T)), vB = s_i32_min(cur, window - 1 - ROWAT(iB % T)); \
    const unsigned short nA = HIDDEN(hA, vA), nB = HIDDEN(hB, vB);
#elif defined(TREE)
#define NV(r_) (old + ((SEES(r_) & here) != 0))
#define VISIBLE const int mA = SEES(iA), mB = SEES(iB);
#elif defined(RING)
#define NV(r_) 1
#define VISIBLE const int qA_ = cur + (iA % T) + 1, qB_ = cur + (iB % T) + 1; \
    const int hA = qA_ % ring, hB = qB_ % ring, vA = s_i32_min(qA_, window), vB = s_i32_min(qB_, window); \
    const unsigned short nA = HIDDEN(hA, vA), nB = HIDDEN(hB, vB);
#else
#define NV(r_) (cur + ((r_) % T) + 1 - base)
#define VISIBLE const int vA = clip(NV(iA)), vB = clip(NV(iB));
#endif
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
    FRESH TURN(base) \
    for (int j = 0; j < C; j += 512) { READ(j, M_) MAXS(XA, j) ROUND(j) } \
    cm = ROWMAX(nA0, nA1, nB0, nB1); REFS(iA, iB, M_##_SOME) TAKE(XA, 0) FRESH }
#define LAST(XE) { const int rb = row + 1 < row1 ? row + 1 : row; \
    for (int j = 0; j < C; j += 512) { EXPS(row, rb, j) CODES(row, rb, j) TAKE(XE, j + 512) } \
    PUTSUMS(row, rb) }
// An odd last row is its own partner: both write the same weights and statistics.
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

// Pages that every row sees. The rows are read ten blocks ahead of their weights: a pair's maxima are complete two blocks before its
// first weight, so that its reductions, and those of the sums of the pair before, fill the gaps of the last two blocks of a pair. A
// pair's buffer takes the first two blocks of the pair after next as soon as it has given its own. A block of both rows lies in eight
// vectors one after the other, so that one pointer reads the staging and one fills it.
#define GET(x_, I_, j_) I_[0] = (j_); const bfloat128 x_ = v_bf16_ld_tnsr_b(I_, scores);
#define GET8(j_) GET(x0, la, (j_)) GET(x4, lb, (j_)) GET(x1, la, (j_) + 128) GET(x5, lb, (j_) + 128) \
    GET(x2, la, (j_) + 256) GET(x6, lb, (j_) + 256) GET(x3, la, (j_) + 384) GET(x7, lb, (j_) + 384)
#define PUT8 *wr++ = x0; *wr++ = x4; *wr++ = x1; *wr++ = x5; *wr++ = x2; *wr++ = x6; *wr++ = x3; *wr++ = x7;
#define TAKE8 p0 = *rd++; p4 = *rd++; p1 = *rd++; p5 = *rd++; p2 = *rd++; p6 = *rd++; p3 = *rd++; p7 = *rd++;
#define MORE nA0 = v_bf16_max_b(nA0, x0); nA1 = v_bf16_max_b(nA1, x1); nB0 = v_bf16_max_b(nB0, x4); nB1 = v_bf16_max_b(nB1, x5); \
    nA0 = v_bf16_max_b(nA0, x2); nA1 = v_bf16_max_b(nA1, x3); nB0 = v_bf16_max_b(nB0, x6); nB1 = v_bf16_max_b(nB1, x7);
#define START nA0 = v_bf16_max_b(x0, x2); nA1 = v_bf16_max_b(x1, x3); nB0 = v_bf16_max_b(x4, x6); nB1 = v_bf16_max_b(x5, x7);
#define CODES8(j_) { WEIGHTS(j_) \
    sa[0] = (j_); v_f8_st_tnsr(sa, P, e0); sa[0] = (j_) + 256; v_f8_st_tnsr(sa, P, e1); \
    sb[0] = (j_); v_f8_st_tnsr(sb, P, e2); sb[0] = (j_) + 256; v_f8_st_tnsr(sb, P, e3); \
    sA = v_f8_mac_acc32_b(e0, hf, sA); sB = v_f8_mac_acc32_b(e2, hf, sB); sA = v_f8_mac_acc32_b(e1, hf, sA); sB = v_f8_mac_acc32_b(e3, hf, sB); }
#define STEP(j_, r_, MAX_) { EXPS(0, 0, j_) GET8(r_) CODES8(j_) TAKE8 PUT8 MAX_ }
// the sums of rows A, B from the sums of their four lane groups, and their way into the statistics
#define SUM4(a_) (((a_).v1 + (a_).v2) + ((a_).v3 + (a_).v4))
#define PUTHELD(ra_, rb_, if_) { float64 _u, _v, _w; float64 _x = hA + GRP(hA, 1, 2, 3, 0, _u), _y = hB + GRP(hB, 1, 2, 3, 0, _v); \
    _x = v_f32_mov_dual_group_all_b(_y, 0xFFFFFFFF, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), _x) + v_f32_mov_dual_group_all_b(_x, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), _y); \
    _x = _x + SHF(_x, P8, _u); _x = _x + SHF(_x, P4, _v); _x = _x + SHF(_x, P2, _w); _x = STAT(_x + SHF(_x, P1, _u)); \
    int5 _at = {0, 1, (ra_), b, 0}, _bt = {0, 1, (rb_), b, 0}; \
    v_f32_st_tnsr(_at, stats, GRP(_x, 0, 0, 0, 0, _u), 0, if_); v_f32_st_tnsr(_bt, stats, GRP(_x, 2, 2, 2, 2, _v), 0, if_); }
#define PAGE_PAIR(XE_, XL_) { \
    la[1] = row + 2; lb[1] = s_i32_min(row + 3, row1 - 1); sa[1] = row; sb[1] = row + 1; \
    LOOPS \
    const bfloat128 tA0 = nA0, tA1 = nA1, tB0 = nB0, tB1 = nB1; \
    la[1] = s_i32_min(row + 4, row1 - 1); lb[1] = s_i32_min(row + 5, row1 - 1); \
    wr = XE_; \
    STEP(C - 1024, 0, START) \
    rd = XL_; \
    STEP(C - 512, 512, MORE) \
    cm = ROWMAX(tA0, tA1, tB0, tB1); \
    REFS(row + 2, s_i32_min(row + 3, row1 - 1), 0) \
    PUTHELD(row - 2, row - 1, row > idx[0]) \
    hA = SUM4(sA); hB = SUM4(sB); ZERO4(sA) ZERO4(sB) row += 2; }
#define LOOPS for (int j = 0; j < C - 1024; j += 512) STEP(j, j + 1024, MORE)
// the first pair, read alone, and the last one, weighted alone
#define FIRST8 { la[1] = row; lb[1] = s_i32_min(row + 1, row1 - 1); FRESH wr = XA; TURN(base) \
    for (int j = 0; j < C; j += 512) { GET8(j) PUT8 MORE ROUND(j) } \
    cm = ROWMAX(nA0, nA1, nB0, nB1); REFS(row, s_i32_min(row + 1, row1 - 1), 0) }
#define LAST8 { sa[1] = row; sb[1] = s_i32_min(row + 1, row1 - 1); \
    for (int j = 0; j < C; j += 512) { EXPS(0, 0, j) CODES8(j) TAKE8 } \
    PUTSUMS(row, s_i32_min(row + 1, row1 - 1)) }
#define PAGE { \
    int odd = 0; float64 hA = 0.f, hB = 0.f; \
    __local__ bfloat128* rd; __local__ bfloat128* wr; \
    int5 la = {0, 0, b, 0, 0}, lb = {0, 0, b, 0, 0}, sa = {0, 0, b, 0, 0}, sb = {0, 0, b, 0, 0}; \
    FIRST8 \
    la[1] = s_i32_min(row + 2, row1 - 1); lb[1] = s_i32_min(row + 3, row1 - 1); wr = XB; \
    { GET8(0) PUT8 START } { GET8(512) PUT8 MORE } \
    rd = XA; TAKE8 \
    for (;;) { \
        if (row + 2 >= row1) break; \
        PAGE_PAIR(XA, XB) odd = 1; \
        if (row + 2 >= row1) break; \
        PAGE_PAIR(XB, XA) odd = 0; } \
    PUTHELD(row - 2, row - 1, row > idx[0]) \
    LAST8 }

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
    const minifloat256 hf = (minifloat256)v_u8_sel_leq_u8_b(lid8, (unsigned char)255, (uchar256)0x30, (uchar256)0);   // 0.5
#ifdef TABLE
    const float unit = KV8_AT(KV8_SCORE, kv8), vmul = KV8_AT(KV8_STATS, kv8);
    const bfloat128 k64 = 8.f * unit;
#else
    const bfloat128 k64 = (bfloat128)v_i16_sel_less_i16_b(lane, (short)16000, (short128)(bfloat128)0.015625f, (short128)(bfloat128)0.f);   // 1/64
#endif
    const char256 by = (char256)((lid8 >> 6) - 8);
    const int C = get_dim_size(scores, 0);
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int row1 = idx[0] + isz[0];
    TABLES
#ifndef RING
    const int G = get_dim_size(scores, 2) / nch;
#endif
#define clip(n_) s_i32_max(s_i32_min((n_), C), 0)
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
        int row = idx[0];
        bfloat128 nA0, nA1, nB0, nB1, cm, dA, dB, p0, p1, p2, p3, p4, p5, p6, p7;
        float256 sA, sB;
        uchar256 uF, uD;
#if defined(RING) && defined(TREE)
        const int base = 0;
        BITS(cur % ring, ring)
        SWEEP(TREERINGS)
#elif defined(TREE)
        // at: the column of the block's first key, old: the page's keys before the block, here: the block's keys that lie in the page
        const int base = pbase + (b / G) * C, at = s_i32_max(s_i32_min(cur - base, C), -16), old = s_i32_max(at, 0);
        const int from = s_i32_max(-at, 0), to = s_i32_max(s_i32_min(C - at, 16), 0), here = (1 << to) - (1 << s_i32_min(from, to));
        if (old >= C && C >= 1024) PAGE else { BITS(at, 0) SWEEP(TREES) }
#elif defined(RING)
        const int base = 0;
        SWEEP(RINGS)
#else
        const int base = pbase + (b / G) * C;
        if (cur + 1 - base >= C && C >= 1024) PAGE else SWEEP(SEEN)
#endif
    }
}
