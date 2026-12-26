// gaudium_ga_softmax_ring: masked softmax of a Gemma 4 SLIDING layer over its K / V ring.
// The layer keeps the keys of the last positions in a ring of RING slots (slot = position & (RING - 1), gaudium_ga_prep ring == 1).
// A row at position p sees the positions (p - W, p]: its own and the W - 1 before it (transformers sliding_window_overlay).
//  in0 scores f32 {RING, R, G}   G kv groups, R = GQ T rows per group, row = hl T + t
//  in1 cursor int32 {1}
//  out0 P bf16 {RING, R, G}: exp(x - m) at the valid slots, 0 elsewhere; interleaved order inside each 128-block exactly like
//       gaudium_attn_softmax_chunk (bf16 lane m <- column m even ? m / 2 : 64 + (m - 1) / 2), matched by the V ring rows (VPERM)
//  out1 stats f32 {64, 2, R, G}: [lane][0] = m (the row's max, 64 equal lanes), [lane][1] = s (sum of the valid exp)
//  valid(slot, row):  ((p - slot) & (RING - 1)) < nv,   nv = min(W, p + 1)
//      mode 0: p = cursor + coff + t        a pass that wrote its own rows into the ring (verify, prefill tile): row t at its position.
//                                           Slots of the pass's later rows (p + 1 .. p + T - 1) are at distance RING - j >= W and masked,
//                                           and so is every stale row of a rejected draft beyond the cursor, as long as RING >= W + T - 1.
//      mode 1: p = cursor + coff - 1        a pass that only READS the ring (a layer or a drafter that shares this layer's keys): every
//                                           row sees the positions below the cursor.
//  The normalisation (1 / s) is not applied here: the PV GEMM gives unnormalised outputs and gaudium_ga_combine scales them (nch = 1).
//  Two sweeps per row (max; exp + sum + store) with the row's scores staged in VLM. exp(d), d <= 0: the Cody-Waite + degree-6 polynomial
//  of gaudium_attn_softmax_chunk (EXPD: max 1 ulp on [-87, 0]; the vendor v_exp_f32 is wrong at 42 inputs).
//  Only the pieces of the ring that a row sees are read; the others get their zeros. Four rows run at a time (softmax_rows.h), what is
//  left over of a box alone. The sums keep one order for every row, that of the slots: the visible slots in ascending order (so where
//  the window wraps round the end of the ring, first the slots from 0 on), those of each 64 slots of a block of 256 in a sum of their
//  own, and these four added at the end. A slot a row does not see adds 0, so neither the pieces left out nor the rows beside it change
//  a bit of its weights or statistics.
//  index space 1-D: point pp = g R + row.   scalars: T, coff, W, mode.   RING <= 4096 and a multiple of 256.
//  -DEXT (gaudium_ga_softmax_ringx): one more input after the cursor, ext int32 {T}: row t also sees the ext[t] positions AFTER its own
//      (the rest of its image block: inside a block of image or video soft tokens a sliding layer attends in both directions,
//      transformers blockwise_overlay). The row's window then ends at e = p + ext[t]: valid = ((e - slot) & (RING - 1)) < nv,
//      nv = min(W + ext[t], e + 1), i.e. the positions (p - W, e]. The later rows of the pass must already be in the ring (the same
//      pass wrote them, or a keys-only pass of the following tile did), and RING >= W + (the rows from p to the last one written).
//      mode is not read (row t at its own position, as mode 0).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
// lanes of the 64 slots starting at slot jj whose ring distance from row k's last position is below its nv
#define ROWS_OK(jj, k) v_i32_cmp_less_b(v_i32_and_b(pl##k - (jj), M1, 0, 0, 1, 0), nv##k, 0, none, 1, 0)
#define ROWS_AT(jj, k) {(jj), row##k, g##k, 0, 0}
#define ROWS_XV(k, v) XV[(k) * 64 + (j >> 6) + (v)]
#define ROWS_EXP_OF(x) EXPD(x)
#include "softmax_rows.h"

__local__ float64 XV[4 * 64];   // the scores of four rows (RING <= 4096)

// row k of the box is point pp_: its place, the last position p it sees and how many up to that one (none: nv <= 0)
#ifdef EXT
#define ROW(k, pp_) const int g##k = (pp_) / RR, row##k = (pp_) - g##k * RR; \
    int5 _x##k = {row##k % T, 0, 0, 0, 0}; const int xr##k = s_i32_ld_g(gen_addr(_x##k, ext)); \
    const int p##k = cur + row##k % T + xr##k, nv##k = s_i32_min(p##k + 1, W + xr##k); \
    const int64 pl##k = (int64)p##k - lane; float64 m##k = NEG;
#else
#define ROW(k, pp_) const int g##k = (pp_) / RR, row##k = (pp_) - g##k * RR; \
    const int p##k = mode ? cur - 1 : cur + row##k % T, nv##k = s_i32_min(p##k + 1, W); \
    const int64 pl##k = (int64)p##k - lane; float64 m##k = NEG;
#endif
// The slots of the positions from first_ up to last_ in whole pieces of `piece` slots: [a0, b0) and, where they wrap round the end of
// the ring, [a1, b1) behind them; both ascending, a0 < a1. [z0, z1) and [z2, z3) are the slots of the ring in neither.
#define PIECES(first_, last_, piece) \
    const int from = s_i32_max(first_, 0) & ~((piece) - 1), to = (s_i32_max(last_, 0) + (piece) - 1) & ~((piece) - 1); \
    const int len = s_i32_min(to - from, RING), at = len == RING ? 0 : from & M1, over = at + len - RING; \
    const int a0 = over > 0 ? 0 : at, b0 = over > 0 ? over : at + len, a1 = over > 0 ? at : RING, b1 = RING; \
    const int z0 = over > 0 ? b0 : 0, z1 = over > 0 ? a1 : a0, z2 = over > 0 ? RING : b0, z3 = RING;
#define STATS(k, s_) { int5 _s = {0, 0, row##k, g##k, 0}; v_f32_st_tnsr(_s, stats, m##k); _s[1] = 1; v_f32_st_tnsr(_s, stats, s_); }

#ifdef EXT
void main(tensor scores, tensor cursor, tensor ext, tensor P, tensor stats, int T, int coff, int W, int mode)
#else
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int coff, int W, int mode)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int RING = get_dim_size(scores, 0), RR = get_dim_size(scores, 1), M1 = RING - 1;
    const float NEG = -1e30f, low = -87.0f, zero = 0.f;
    const bool64 none = v_i32_cmp_less_b(lane, 0);
    const bfloat128 none16 = 0;
    const int end = idx[0] + isz[0];
    for (int pp = idx[0]; pp < end;) {
        const int left = end - pp;
        if (left >= 4 || (left == 3 && isz[0] >= 4)) {
            const int f = s_i32_min(pp, end - 4);   // (of three left over, the row before them runs again and writes the same)
            ROW(0, f) ROW(1, f + 1) ROW(2, f + 2) ROW(3, f + 3)
            PIECES(s_i32_min(s_i32_min(p0 - nv0, p1 - nv1), s_i32_min(p2 - nv2, p3 - nv3)) + 1, s_i32_max(s_i32_max(p0, p1), s_i32_max(p2, p3)) + 1, 128)
#define SWEEP1(a_, b_) for (int j = a_; j < b_; j += 128) { \
                ROWS_MAX(0, 0) ROWS_MAX(0, 1) ROWS_MAX(1, 0) ROWS_MAX(1, 1) ROWS_MAX(2, 0) ROWS_MAX(2, 1) ROWS_MAX(3, 0) ROWS_MAX(3, 1) }
            SWEEP1(a0, b0) SWEEP1(a1, b1)
            m0 = REDUCE_MAX64(m0, P8, P4, P2, P1); m1 = REDUCE_MAX64(m1, P8, P4, P2, P1);
            m2 = REDUCE_MAX64(m2, P8, P4, P2, P1); m3 = REDUCE_MAX64(m3, P8, P4, P2, P1);
            // the pieces in the first half of their block of 256 slots, then those in the second: eight sums at a time
#define SWEEP2(a_, b_, h, A, B) for (int j = (a_) + (((a_) & 128) ^ (h)); j < b_; j += 256) { \
                const float64 e0 = ROWS_EXP(0, 0), f0 = ROWS_EXP(0, 1), e1 = ROWS_EXP(1, 0), f1 = ROWS_EXP(1, 1); \
                const float64 e2 = ROWS_EXP(2, 0), f2 = ROWS_EXP(2, 1), e3 = ROWS_EXP(3, 0), f3 = ROWS_EXP(3, 1); \
                A##0 = A##0 + e0; B##0 = B##0 + f0; A##1 = A##1 + e1; B##1 = B##1 + f1; \
                A##2 = A##2 + e2; B##2 = B##2 + f2; A##3 = A##3 + e3; B##3 = B##3 + f3; \
                ROWS_PUT(0, e0, f0) ROWS_PUT(1, e1, f1) ROWS_PUT(2, e2, f2) ROWS_PUT(3, e3, f3) }
            float64 u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
            SWEEP2(a0, b0, 0, u, v) SWEEP2(a1, b1, 0, u, v)
            u0 = u0 + v0; u1 = u1 + v1; u2 = u2 + v2; u3 = u3 + v3;
            float64 w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
            SWEEP2(a0, b0, 128, w, y) SWEEP2(a1, b1, 128, w, y)
            u0 = u0 + (w0 + y0); u1 = u1 + (w1 + y1); u2 = u2 + (w2 + y2); u3 = u3 + (w3 + y3);
            u0 = REDUCE64(u0, P8, P4, P2, P1); u1 = REDUCE64(u1, P8, P4, P2, P1);
            u2 = REDUCE64(u2, P8, P4, P2, P1); u3 = REDUCE64(u3, P8, P4, P2, P1);
            STATS(0, u0) STATS(1, u1) STATS(2, u2) STATS(3, u3)
#define ZEROS4(a_, b_) for (int j = a_; j < b_; j += 128) { ROWS_ZERO(0) ROWS_ZERO(1) ROWS_ZERO(2) ROWS_ZERO(3) }
            ZEROS4(z0, z1) ZEROS4(z2, z3)
            pp = f + 4;
        } else {
            ROW(0, pp)
            PIECES(p0 - nv0 + 1, p0 + 1, 256)
            float64 m1 = NEG, m2 = NEG, m3 = NEG;
#define ONE_MAX(v, m_) { int5 _c = ROWS_AT(j + 64 * (v), 0); const float64 _x = v_f32_ld_tnsr_b(_c, scores); \
                ROWS_XV(0, v) = _x; m_ = v_f32_max_vb(m_, _x, 0, m_, ROWS_OK(j + 64 * (v), 0), 0); }
#define ONE1(a_, b_) for (int j = a_; j < b_; j += 256) { ONE_MAX(0, m0) ONE_MAX(1, m1) ONE_MAX(2, m2) ONE_MAX(3, m3) }
            ONE1(a0, b0) ONE1(a1, b1)
            m0 = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), P8, P4, P2, P1);
            float64 s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#define ONE2(a_, b_) for (int i = a_; i < b_; i += 256) { \
                int j = i; const float64 e0 = ROWS_EXP(0, 0), e1 = ROWS_EXP(0, 1), e2 = ROWS_EXP(0, 2), e3 = ROWS_EXP(0, 3); \
                s0 = s0 + e0; s1 = s1 + e1; s2 = s2 + e2; s3 = s3 + e3; \
                ROWS_PUT(0, e0, e1) j = i + 128; ROWS_PUT(0, e2, e3) }
            ONE2(a0, b0) ONE2(a1, b1)
            const float64 s = REDUCE64((s0 + s1) + (s2 + s3), P8, P4, P2, P1);
            STATS(0, s)
#define ZEROS1(a_, b_) for (int j = a_; j < b_; j += 128) ROWS_ZERO(0)
            ZEROS1(z0, z1) ZEROS1(z2, z3)
            ++pp;
        }
    }
}
