// gaudium_attn_softmax16_ring: 2-row software-pipelined, branchless BF16-score sliding-window
// ring softmax matching attn_softmax16 (-DPOLY8, zero SFU LUTs -> 80 KiB Large VLM).
//
// Reads Q K^T scores in units of 1/512 octave over a circular ring buffer of `ring` slots
// (e.g. 2560, multiple of 256, <= 4096) with sliding window `window` (e.g. 2048 <= ring).
// Writes natural-order BF16 unnormalised weights P = exp(x - m) and per-row statistics
// stats[64, 2, R, B] (m in natural units, s = sum(P)) in the exact format of attn_softmax16,
// so attn128_combine_vp normalises the output of P V directly.
//
// Visibility: for query position q_pos = cur + t0 + (row % T),
//   lo_pos = max(0, q_pos - window + 1),  lo = lo_pos % ring,  len = q_pos - lo_pos + 1.
// For every ring slot s in [0, ring):
//   d = s - lo;  dw = (d < 0) ? (d + ring) : d;  visible iff dw < len.
// Holds identically whether the window wraps across slot 0 or not, with zero scalar branches
// inside the key loop. Masked slots are staged as negb (-3e38 bf16) and zeroed in pass 2 via
// a single sel_eq(x, negb, 0, exp) compare (valid scores in 1/512 octave never reach -3e38).
//
//  in0 scores bf16 {C, R, B}    C == ring (multiple of 256, <= 4096)
//  in1 cursor int32 {1}         tile's first token position cur >= 0
//  out0 P     bf16 {C, R, B}    exp(x - m) on visible ring slots, 0 elsewhere
//  out1 stats f32  {64, 2, R, B} [lane][0] = m * ln2/512, [lane][1] = sum(P)
//  index space 2-D: dim0 = R, dim1 = B.
//  scalars: T (rows per token block), t0 (first token of block in tile), window, ring.
// -DTREE: the rows of a drafted block, which need not stand one behind the other. One more input behind the cursor, rows int32 {32}:
//  rows[t] is the number of places between row t and the first one, and bit s of rows[16 + t] says whether row t sees the key of row s,
//  which stands at cursor + s whatever its row's place is. A row sees the keys before the block as ever, and of the block's own keys
//  those of its bits. T <= 16. With rows[t] = t and the bits 0 .. t a row gets the plain build's bytes.
// -DTREE -DPAGE: the same for a causal page, with attn_softmax16's scalars T, nch, coff, pbase and its bytes. C a multiple of 512. A row
//  that sees no key of the page writes m = -1e30, s = 0, P = 0.
#include "attn_softmax16_coeffs.h"
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _r = v_f32_shuffle_b(_a, P8, 0, _r); _a = v_f32_max_b(_a, _r); _r = v_f32_shuffle_b(_a, P4, 0, _r); _a = v_f32_max_b(_a, _r); \
    _r = v_f32_shuffle_b(_a, P2, 0, _r); _a = v_f32_max_b(_a, _r); _r = v_f32_shuffle_b(_a, P1, 0, _r); _a = v_f32_max_b(_a, _r); _a; })
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _r = v_f32_shuffle_b(_a, P8, 0, _r); _a = _a + _r; _r = v_f32_shuffle_b(_a, P4, 0, _r); _a = _a + _r; \
    _r = v_f32_shuffle_b(_a, P2, 0, _r); _a = _a + _r; _r = v_f32_shuffle_b(_a, P1, 0, _r); _a = _a + _r; _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define S16_LN2U 0.0013538030870311432f
#define EXP16(x_, m_) ({ short128 _t = v_convert_bf16_to_i16_b(v_bf16_sub_b((x_), (m_)), SW_RHNE); \
    bfloat128 _f = v_convert_i16_to_bf16_b(v_i16_and_b(_t, (short128)511), SW_RHNE); \
    bfloat128 _q = v_bf16_madd_b(_f, (bfloat128)S16_Q2, (bfloat128)S16_Q1); \
    _q = v_bf16_madd_b(_q, _f, (bfloat128)1.0f); \
    short128 _z = v_i16_ash_b(_t, (char256)-9); \
    v_bf16_form_fp_num_ie_b((char256)_z, _q, _q, SW_ADD_BIAS); })
#define ROWMAX2(na_, nb_) ({ float128 _w = v_convert_bf16_to_f32_all_b(v_bf16_max_b((na_), (nb_))); REDUCE_MAX64(v_f32_max_b(_w.v1, _w.v2), P8, P4, P2, P1); })
#define TO16(mf_) ({ float128 _p; _p.v1 = (mf_); _p.v2 = (mf_); v_convert_f32_to_bf16_all_b(_p); })
#define SUM2(a_, b_) ({ float64 _s = ((a_).v1 + (a_).v2) + ((b_).v1 + (b_).v2); REDUCE64(_s, P8, P4, P2, P1); })

// Two row pairs of up to 4096 scores each (4 * 32 = 128 vectors = 32 KiB VLM, zero SFU LUTs).
__local__ bfloat128 XS[128];
#define XA (XS)
#define XB (XS + 64)

static inline bfloat128 rmask_load(bfloat128 y, short128 lane, int j, int lo, int len, int ring, short128 negb16)
{
    const short128 d = lane + (short)(j - lo);
    const short128 dw = v_i16_sel_less_i16_b(d, (short)0, d + (short)ring, d);
    return (bfloat128)v_i16_sel_less_i16_b(dw, (short)len, (short128)y, negb16);
}

#ifdef TREE
// E: the bit of each key of the block, 0 for the keys before it. len counts those alone, the others go by the row's bits.
__local__ short128 E[32];
#define ROWAT(i_) s_i32_ld_g((__global__ int*)gen_addr(((int5){(i_), 0, 0, 0, 0}), rows))
#define SEES(r_) ROWAT(16 + (r_) % T)
static inline bfloat128 tree_load(bfloat128 y, short128 lane, int j, int lo, int len, int wrap, int sees, short128 negb16)
{
    const short128 d = lane + (short)(j - lo);
    const short128 own = v_i16_sel_neq_i16_b(v_i16_and_b(E[j >> 7], (short)sees), (short)0, (short128)y, negb16);
    return (bfloat128)v_i16_sel_less_i16_b(wrap ? v_i16_sel_less_i16_b(d, (short)0, d + (short)wrap, d) : d, (short)len, (short128)y, own);
}
// (a shift by a place outside the block would wrap around, so its lane is cleared)
#define BITS(at_, wrap_) for (int j = 0; j < C; j += 128) { short128 _d = lane + (short)(j - (at_)); \
    if (wrap_) _d = v_i16_sel_less_i16_b(_d, (short)0, _d + (short)(wrap_), _d); \
    const short128 _in = v_i16_and_b(_d, (short)15); E[j >> 7] = v_i16_sel_eq_i16_b(_in, _d, v_i16_shl_b((short128)1, _in), (short128)0); }
#ifdef PAGE
#define WRAP 0
#define SEEN_ROW(r_) (all || old > 0 || (SEES(r_) & here) != 0)
#else
#define WRAP ring
#define SEEN_ROW(r_) 1
#endif
// lo and the row's bits travel in one number: the ring has at most 4096 slots
#define KEYS(y_, j_, lo_, len_) (all ? (y_) : tree_load((y_), lane, (j_), (lo_) & 0x7FFF, (len_), WRAP, (lo_) >> 15, negb16))
#else
#define SEEN_ROW(r_) 1
#define KEYS(y_, j_, lo_, len_) rmask_load((y_), lane, (j_), (lo_), (len_), ring, negb16)
#endif
#define WEIGHTS(x_, mb_) (all ? EXP16(x_, mb_) : exp_masked((x_), (mb_), negb16, zero16))

static inline bfloat128 exp_masked(bfloat128 x, bfloat128 mb, short128 negb16, short128 zero16)
{
    const bfloat128 e = EXP16(x, mb);
    return (bfloat128)v_i16_sel_eq_i16_b((short128)x, negb16, zero16, (short128)e);
}

#if defined(TREE) && defined(PAGE)
#define RING_PARAMS(r_, lo_, len_) do { lo_ = all ? 0 : SEES(r_) << 15; len_ = old; } while (0)
#elif defined(TREE)
#define RING_PARAMS(r_, lo_, len_) do { \
    const int _qp = cur + t0 + ROWAT((r_) % T); \
    const int _lp = _qp - window + 1 > 0 ? _qp - window + 1 : 0; \
    lo_ = (_lp % ring) | (SEES(r_) << 15); \
    len_ = cur + t0 - _lp; \
} while (0)
#else
#define RING_PARAMS(r_, lo_, len_) do { \
    const int _qp = cur + t0 + ((r_) % T); \
    const int _lp = _qp - window + 1 > 0 ? _qp - window + 1 : 0; \
    lo_ = _lp % ring; \
    len_ = _qp - _lp + 1; \
} while (0)
#endif

// keys behind the last whole block of 512 (a page has none)
#ifdef PAGE
#define REST(j_) 0
#else
#define REST(j_) ((j_) < C)
#endif

#define R_L4(X_, xo_, na_, nb_, cn_, lo_, len_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
    cn_[0] = (j_);       bfloat128 y0 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_),       lo_, len_); \
    cn_[0] = (j_) + 128; bfloat128 y1 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 128, lo_, len_); \
    cn_[0] = (j_) + 256; bfloat128 y2 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 256, lo_, len_); \
    cn_[0] = (j_) + 384; bfloat128 y3 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 384, lo_, len_); \
    X_[q_] = y0; X_[q_ + 1] = y1; X_[q_ + 2] = y2; X_[q_ + 3] = y3; \
    na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); na_ = v_bf16_max_b(na_, y2); nb_ = v_bf16_max_b(nb_, y3); }

#define R_L2(X_, xo_, na_, nb_, cn_, lo_, len_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
    cn_[0] = (j_);       bfloat128 y0 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_),       lo_, len_); \
    cn_[0] = (j_) + 128; bfloat128 y1 = KEYS(v_bf16_ld_tnsr_b(cn_, scores), (j_) + 128, lo_, len_); \
    X_[q_] = y0; X_[q_ + 1] = y1; \
    na_ = v_bf16_max_b(na_, y0); nb_ = v_bf16_max_b(nb_, y1); }

#define R_E4(X_, xo_, mb_, a_, b_, r_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
    const bfloat128 e0 = WEIGHTS(X_[q_],     (mb_)); \
    const bfloat128 e1 = WEIGHTS(X_[q_ + 1], (mb_)); \
    const bfloat128 e2 = WEIGHTS(X_[q_ + 2], (mb_)); \
    const bfloat128 e3 = WEIGHTS(X_[q_ + 3], (mb_)); \
    a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); \
    a_ = v_bf16_mac_acc32_b(e2, one, a_); b_ = v_bf16_mac_acc32_b(e3, one, b_); \
    int5 oc_ = {(j_), (r_), b, 0, 0}; \
    v_bf16_st_tnsr(oc_, P, e0); oc_[0] = (j_) + 128; v_bf16_st_tnsr(oc_, P, e1); \
    oc_[0] = (j_) + 256; v_bf16_st_tnsr(oc_, P, e2); oc_[0] = (j_) + 384; v_bf16_st_tnsr(oc_, P, e3); }

#define R_E2(X_, xo_, mb_, a_, b_, r_, j_) { const int q_ = (xo_) + ((j_) >> 7); \
    const bfloat128 e0 = WEIGHTS(X_[q_],     (mb_)); \
    const bfloat128 e1 = WEIGHTS(X_[q_ + 1], (mb_)); \
    a_ = v_bf16_mac_acc32_b(e0, one, a_); b_ = v_bf16_mac_acc32_b(e1, one, b_); \
    int5 oc_ = {(j_), (r_), b, 0, 0}; \
    v_bf16_st_tnsr(oc_, P, e0); oc_[0] = (j_) + 128; v_bf16_st_tnsr(oc_, P, e1); }

#define R_MSTAT(r_, mf_) do { int5 _sc = {0, 0, (r_), b, 0}; v_f32_st_tnsr(_sc, stats, SEEN_ROW(r_) ? (mf_) * S16_LN2U : (float64)-1e30f); } while (0)
#define R_SSTAT(r_, s_)  do { int5 _sc = {0, 1, (r_), b, 0}; v_f32_st_tnsr(_sc, stats, (s_)); } while (0)

#define R_PAIRN(XE, XL) { \
    const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB); \
    R_MSTAT(row, mfA); R_MSTAT(row + 1, mfB); \
    int loA, lenA, loB, lenB; \
    RING_PARAMS(row + 2, loA, lenA); \
    RING_PARAMS(row + 3, loB, lenB); \
    int5 cA = {0, row + 2, b, 0, 0}, cB = {0, row + 3, b, 0, 0}; \
    bfloat128 nA0 = negb, nA1 = negb, nB0 = negb, nB1 = negb; \
    int j = 0; \
    for (; j + 512 <= C; j += 512) { \
        R_E4(XE, 0,  mbA, aA, bA, row,     j) \
        R_L4(XL, 0,  nA0, nA1, cA, loA, lenA, j) \
        R_E4(XE, 32, mbB, aB, bB, row + 1, j) \
        R_L4(XL, 32, nB0, nB1, cB, loB, lenB, j) \
    } \
    if (REST(j)) { \
        R_E2(XE, 0,  mbA, aA, bA, row,     j) \
        R_L2(XL, 0,  nA0, nA1, cA, loA, lenA, j) \
        R_E2(XE, 32, mbB, aB, bB, row + 1, j) \
        R_L2(XL, 32, nB0, nB1, cB, loB, lenB, j) \
    } \
    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB); \
    aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA; \
    const float64 mnA = ROWMAX2(nA0, nA1), mnB = ROWMAX2(nB0, nB1); \
    R_SSTAT(row, sA); R_SSTAT(row + 1, sB); \
    mfA = mnA; mfB = mnB; \
    row += 2; }

#define R_PAIRL(XE) { \
    const bfloat128 mbA = TO16(mfA), mbB = TO16(mfB); \
    R_MSTAT(row, mfA); R_MSTAT(row + 1, mfB); \
    int j = 0; \
    for (; j + 512 <= C; j += 512) { \
        R_E4(XE, 0,  mbA, aA, bA, row,     j) \
        R_E4(XE, 32, mbB, aB, bB, row + 1, j) \
    } \
    if (REST(j)) { \
        R_E2(XE, 0,  mbA, aA, bA, row,     j) \
        R_E2(XE, 32, mbB, aB, bB, row + 1, j) \
    } \
    const float64 sA = SUM2(aA, bA), sB = SUM2(aB, bB); \
    R_SSTAT(row, sA); R_SSTAT(row + 1, sB); \
    row += 2; }

// All rows of batch b. all_: every row sees every key of the page, and nothing has to be masked. ahead_: the scores of the next two
// rows are read while the weights of these two are written, in the same loop. That takes most of the kernel's instructions, of which
// the card holds 64 KiB at a time.
#define ROWS_OF(all_, ahead_) { const int all = (all_); \
    while (row + 1 < row1) { \
        int loA, lenA, loB, lenB; \
        RING_PARAMS(row, loA, lenA); \
        RING_PARAMS(row + 1, loB, lenB); \
        int5 cA = {0, row, b, 0, 0}, cB = {0, row + 1, b, 0, 0}; \
        bfloat128 nA0 = negb, nA1 = negb, nB0 = negb, nB1 = negb; \
        int j = 0; \
        for (; j + 512 <= C; j += 512) { \
            R_L4(XA, 0,  nA0, nA1, cA, loA, lenA, j) \
            R_L4(XA, 32, nB0, nB1, cB, loB, lenB, j) \
        } \
        if (REST(j)) { \
            R_L2(XA, 0,  nA0, nA1, cA, loA, lenA, j) \
            R_L2(XA, 32, nB0, nB1, cB, loB, lenB, j) \
        } \
        float64 mfA = ROWMAX2(nA0, nA1), mfB = ROWMAX2(nB0, nB1); \
        float128 aA, bA, aB, bB; \
        aA.v1 = 0.f; aA.v2 = 0.f; bA = aA; aB = aA; bB = aA; \
        int parity = 0; \
        while ((ahead_) && row + 3 < row1) { \
            if (!parity) { R_PAIRN(XA, XB) } \
            else         { R_PAIRN(XB, XA) } \
            parity ^= 1; \
        } \
        if (!parity) { R_PAIRL(XA) } \
        else         { R_PAIRL(XB) } \
        if (ahead_) break; \
    } \
    if (row < row1) { \
        int lo, len; \
        RING_PARAMS(row, lo, len); \
        int5 c = {0, row, b, 0, 0}; \
        bfloat128 n0 = negb, n1 = negb; \
        int j = 0; \
        for (; j + 512 <= C; j += 512) { \
            R_L4(XA, 0, n0, n1, c, lo, len, j) \
        } \
        if (REST(j)) { \
            R_L2(XA, 0, n0, n1, c, lo, len, j) \
        } \
        const float64 mf = ROWMAX2(n0, n1); \
        const bfloat128 mb = TO16(mf); \
        R_MSTAT(row, mf); \
        float128 a0, b0; \
        a0.v1 = 0.f; a0.v2 = 0.f; b0 = a0; \
        j = 0; \
        for (; j + 512 <= C; j += 512) { \
            R_E4(XA, 0, mb, a0, b0, row, j) \
        } \
        if (REST(j)) { \
            R_E2(XA, 0, mb, a0, b0, row, j) \
        } \
        R_SSTAT(row, SUM2(a0, b0)); \
    } }

#if defined(TREE) && defined(PAGE)
void main(tensor scores, tensor cursor, tensor rows, tensor P, tensor stats, int T, int nch, int t0, int pbase)
#elif defined(TREE)
void main(tensor scores, tensor cursor, tensor rows, tensor P, tensor stats, int T, int t0, int window, int ring)
#else
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int t0, int window, int ring)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const short128 lane = (short128)read_lane_id_2b_b();
    const int C = get_dim_size(scores, 0);
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    const bfloat128 negb = -3.0e38f;
    const short128 negb16 = (short128)negb;
    const short128 zero16 = 0;
    const bfloat128 one = 1.0f;
    const int row0 = idx[0], row1 = idx[0] + isz[0];
#if defined(TREE) && defined(PAGE)
    const int G = get_dim_size(scores, 2) / nch;
#elif defined(TREE)
    BITS((cur + t0) % ring, ring)
#endif

    for (int b = idx[1]; b < idx[1] + isz[1]; ++b) {
        int row = row0;
#if defined(TREE) && defined(PAGE)
        // at: the column of the block's first key, old: the page's keys before the block, here: the block's keys that lie in the page
        const int off = cur + t0 - pbase - (b / G) * C;
        const int at = off < -16 ? -16 : off < C ? off : C, old = at > 0 ? at : 0;
        const int from = at < 0 ? -at : 0, to = C - at < 16 ? C - at : 16, here = from < to ? (1 << to) - (1 << from) : 0;
        if (old >= C) ROWS_OF(1, 1) else { BITS(at, 0) ROWS_OF(0, 0) }
#else
        ROWS_OF(0, 1)
#endif
    }
}
