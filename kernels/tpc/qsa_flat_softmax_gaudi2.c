// gaudium_qsa_flat_softmax: the softmax of prompt rows over the first positions of the cache where they lie, in one piece.
//  in0 scores f32 {C, R, nch}: rows of one K/V head, row = h * T + t, by every key of a chunk of C positions (a multiple of 2048)
//  in1 cursor int32 {1}
//  in2 qsel int32 {64, NW, T}: the attended positions of gaudium_qsa_select: bit k of lane l of vector w is position 2048 w + 64 k + l
//      (attn_softmax_chunk -DQSA reads the same words)
//  out0 P bf16 {C * nch, R}: exp(x - m) at the attended positions, 0 elsewhere, bf16 lane m <- position m even ? m/2 : 64 + (m-1)/2 of a
//      128-position page, as the V cache rows lie
//  out1 stats f32 {64, 2, R}: [.][0] = m (row max), [.][1] = s, the sum of the terms that no order changes (qsa_sum.h), 64 equal lanes each
//  A row at p = cursor + t attends to positions 0 .. p, all of them while p + 1 <= dense, else those of qsel.
//  The exp, its rounding to bf16, m and s are those of gaudium_qsa_sp_softmax -DGROUPS over the same positions.
//  Sweep 1 of row r + 1 (load, mask, max) runs inside sweep 2 of row r (load, mask, exp, sum, store).
//  -DPACKED build: + in3 plan int32 {64, 1 + NS, T} of gaudium_qsa_pack. A row picks about 2,100 positions of all it sees: its scores are
//      loaded once, masked and laid into the bins of the plan, vectors of 64 positions that share no attended lane into one. The maximum,
//      the exponentials and their sum run over the bins, and each position then takes its value out of its bin. A term does not depend on
//      its vector and the sum not on the order, so the result is the same to the bit. Rows without a plan as before.
//  scalars: T, dense.   Index space {R}.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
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
#include "qsa_sum.h"

#ifdef PACKED
// Sixteen vectors of 64 positions a round: q holds their bits, eight words of the plan their bins. Eight in a row never share one.
#define WORD(i_) const unsigned w##i_ = s_u32_ld_g(gen_addr(pc, plan)); pc[0] += 1;
#define BINS(i_, l_, h_) const unsigned b##l_ = AT_BIN(w##i_ & 0xFFFF), b##h_ = AT_BIN(w##i_ >> 16);
#define WORDS8() WORD(0) WORD(1) WORD(2) WORD(3) WORD(4) WORD(5) WORD(6) WORD(7) \
        BINS(0, 0, 1) BINS(1, 2, 3) BINS(2, 4, 5) BINS(3, 6, 7) BINS(4, 8, 9) BINS(5, 10, 11) BINS(6, 12, 13) BINS(7, 14, 15)
#define LOAD(i_) const float64 y##i_ = v_f32_ld_tnsr_b(c, scores); c[0] += 64;
#define LAY(i_) const float64 z##i_ = PICK(1 << i_, v_f32_ld_l_v_b(b##i_), y##i_);
#define KEEP(i_) v_f32_st_l_v(b##i_, z##i_);
#define TAKE(i_) const float64 e##i_ = PICK(1 << i_, 0.f, v_f32_ld_l_v_b(b##i_));
#define PUT(i_, j_) { float128 _p; _p.v1 = e##i_; _p.v2 = e##j_; v_bf16_st_tnsr(o, P, v_convert_f32_to_bf16_all_b(_p)); o[0] += 128; }
#define EIGHT(M_) M_(0) M_(1) M_(2) M_(3) M_(4) M_(5) M_(6) M_(7)
#define MORE(M_) M_(8) M_(9) M_(10) M_(11) M_(12) M_(13) M_(14) M_(15)
// (declared, so that the compiler keeps what it spills out of them)
__local__ float64 bin[128];
#define AT_BIN(b_) ((unsigned)bin + (b_))
#define PICK(bit_, a_, b_) v_f32_sel_eq_i32_b(q, (bit_), (a_), (b_), SW_MASK_EQ_ZERO)
void main(tensor scores, tensor cursor, tensor qsel, tensor plan, tensor P, tensor stats, int T, int dense)
#else
void main(tensor scores, tensor cursor, tensor qsel, tensor P, tensor stats, int T, int dense)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    const int C = get_dim_size(scores, 0), L = get_dim_size(P, 0);
    const float NEG = -1e30f;
    const int row0 = idx[0], row1 = idx[0] + isz[0];
    // the positions a row of the box can see: the step's last row bounds them
    int jmax = (cur + T + 255) & ~255;
    if (jmax > L) jmax = L;
    const int5 step = {256, 0, 0, 0, 0};
    float64 m = NEG, n0, n1, n2, n3;
    int64 a0, a1, a2, a3;
    int xv = 0, nv = 0;
    int xt = 0, nt = 0;
// row r_ as this row (x) or as the next one (n)
#define ROW(v_, t_, r_) { t_ = (r_) % T; v_ = cur + t_ + 1; }
#define WORDS(q_, v_, t_, w_) int64 q_ = -1; if ((v_) > dense) { int5 _q = {0, (w_), (t_), 0, 0}; q_ = v_i32_ld_tnsr_b(_q, qsel); }
#define BIT(x_, q_, bit_) v_f32_sel_eq_i32_b(v_i32_and_b((q_), (bit_)), 0, NEG, (x_))
#define END(x_, k_, v_) v_f32_sel_less_i32_b(col + (k_), (v_), (x_), NEG)
#define S1(n_) { float64 y0 = v_f32_ld_tnsr_b(c0, scores), y1 = v_f32_ld_tnsr_b(c1, scores), y2 = v_f32_ld_tnsr_b(c2, scores), y3 = v_f32_ld_tnsr_b(c3, scores); \
        c0 = c0 + step; c1 = c1 + step; c2 = c2 + step; c3 = c3 + step; \
        y0 = END(BIT(y0, qn, 1), 0, n_); y1 = END(BIT(y1, qn, 2), 64, n_); y2 = END(BIT(y2, qn, 4), 128, n_); y3 = END(BIT(y3, qn, 8), 192, n_); \
        qn = v_i32_shr_b(qn, 4); \
        n0 = v_f32_max_b(n0, y0); n1 = v_f32_max_b(n1, y1); n2 = v_f32_max_b(n2, y2); n3 = v_f32_max_b(n3, y3); }
#define TERM(x_) v_f32_sel_eq_f32_b((x_), NEG, 0.f, EXPD((x_) - m))
#define S2(v_) { float64 x0 = v_f32_ld_tnsr_b(d0, scores), x1 = v_f32_ld_tnsr_b(d1, scores), x2 = v_f32_ld_tnsr_b(d2, scores), x3 = v_f32_ld_tnsr_b(d3, scores); \
        d0 = d0 + step; d1 = d1 + step; d2 = d2 + step; d3 = d3 + step; \
        x0 = END(BIT(x0, qx, 1), 0, v_); x1 = END(BIT(x1, qx, 2), 64, v_); x2 = END(BIT(x2, qx, 4), 128, v_); x3 = END(BIT(x3, qx, 8), 192, v_); \
        qx = v_i32_shr_b(qx, 4); \
        float64 e0 = TERM(x0), e1 = TERM(x1), e2 = TERM(x2), e3 = TERM(x3); \
        ESUM(a0, e0) ESUM(a1, e1) ESUM(a2, e2) ESUM(a3, e3) \
        float128 pa; pa.v1 = e0; pa.v2 = e1; float128 pb; pb.v1 = e2; pb.v2 = e3; \
        v_bf16_st_tnsr(o0, P, v_convert_f32_to_bf16_all_b(pa)); v_bf16_st_tnsr(o1, P, v_convert_f32_to_bf16_all_b(pb)); \
        o0 = o0 + step; o1 = o1 + step; }
#define AT(a_, b_, c_, d_, r_, ch_, jg_) int5 a_ = {(jg_), (r_), (ch_), 0, 0}, b_ = {(jg_) + 64, (r_), (ch_), 0, 0}, c_ = {(jg_) + 128, (r_), (ch_), 0, 0}, d_ = {(jg_) + 192, (r_), (ch_), 0, 0};
#define NEXT_MAX() REDUCE_MAX64(v_f32_max_b(v_f32_max_b(n0, n1), v_f32_max_b(n2, n3)), P8, P4, P2, P1)
#ifdef PACKED
// The scalar reads of a plan wait for its lines of 128 bytes, unless the row before has asked for them.
#define AHEAD(r_) { int _v, _t; ROW(_v, _t, r_) if (_v > dense) { \
        int5 _h = {0, 0, _t, 0, 0}; prefetch((__global__ void*)gen_addr(_h, plan)); \
        for (int _s = 0; _s << 13 < _v; ++_s) { int5 _a = {0, 1 + _s, _t, 0, 0}, _b = {32, 1 + _s, _t, 0, 0}; \
            prefetch((__global__ void*)gen_addr(_a, plan)); prefetch((__global__ void*)gen_addr(_b, plan)); } } }
    AHEAD(row0)
    for (int row = row0; row < row1; ++row) {
        int bins;
        if (row + 1 < row1) AHEAD(row + 1)
        ROW(xv, xt, row)
        { int5 hc = {0, 0, xt, 0, 0}; bins = xv > dense ? s_i32_ld_g(gen_addr(hc, plan)) : 0; }
        int5 sc = {0, 0, row, 0, 0};
        int end;   // of the row's positions, whole steps of a loop
        if (bins > 0) {
            bins = (bins + 3) & ~3;
            end = (xv + 1023) & ~1023;
            for (int b = 0; b < bins; b += 4) { const unsigned a = AT_BIN(b * 256); v_f32_st_l_v(a, NEG); v_f32_st_l_v(a + 256, NEG); v_f32_st_l_v(a + 512, NEG); v_f32_st_l_v(a + 768, NEG); }
#define MINE(jg_) int64 q; { int5 _q = {0, (jg_) >> 11, xt, 0, 0}; q = v_i32_ld_tnsr_b(_q, qsel); \
            if ((jg_) + 2048 > xv) { /* the masks hold every position behind the row's own */ \
                const int64 _n = v_i32_max_b(v_i32_shr_b((xv - (jg_) + 63) - lane, 6), 0); \
                q = q & v_i32_sel_less_i32_b(_n, 32, v_i32_shl_b((int64)1, _n) - 1, -1); } } \
            int5 pc = {((jg_) >> 7) & 63, 1 + ((jg_) >> 13), xt, 0, 0};
            for (int jg = 0; jg < end; jg += 2048) {
                const int ch = jg / C, je = jg + 2048 < end ? jg + 2048 : end;
                MINE(jg)
                int5 c = {jg - ch * C, row, ch, 0, 0};
                for (int j = jg; j < je; j += 1024) {
                    WORDS8()
                    EIGHT(LOAD) MORE(LOAD)
                    EIGHT(LAY) EIGHT(KEEP)
                    MORE(LAY) MORE(KEEP)
                    q = v_i32_shr_b(q, 16);
                }
            }
            n0 = NEG; n1 = NEG; n2 = NEG; n3 = NEG;
            for (int b = 0; b < bins; b += 4) { const unsigned a = AT_BIN(b * 256);
                n0 = v_f32_max_b(n0, v_f32_ld_l_v_b(a)); n1 = v_f32_max_b(n1, v_f32_ld_l_v_b(a + 256)); n2 = v_f32_max_b(n2, v_f32_ld_l_v_b(a + 512)); n3 = v_f32_max_b(n3, v_f32_ld_l_v_b(a + 768)); }
            m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(n0, n1), v_f32_max_b(n2, n3)), P8, P4, P2, P1);
            a0 = 0; a1 = 0; a2 = 0; a3 = 0;
            for (int b = 0; b < bins; b += 4) { const unsigned a = AT_BIN(b * 256);
                const float64 x0 = v_f32_ld_l_v_b(a), x1 = v_f32_ld_l_v_b(a + 256), x2 = v_f32_ld_l_v_b(a + 512), x3 = v_f32_ld_l_v_b(a + 768);
                const float64 e0 = TERM(x0), e1 = TERM(x1), e2 = TERM(x2), e3 = TERM(x3);
                ESUM(a0, e0) ESUM(a1, e1) ESUM(a2, e2) ESUM(a3, e3)
                v_f32_st_l_v(a, e0); v_f32_st_l_v(a + 256, e1); v_f32_st_l_v(a + 512, e2); v_f32_st_l_v(a + 768, e3); }
            for (int jg = 0; jg < end; jg += 2048) {
                const int je = jg + 2048 < end ? jg + 2048 : end;
                MINE(jg)
                int5 o = {jg, row, 0, 0, 0};
                for (int j = jg; j < je; j += 1024) {
                    WORDS8()
                    EIGHT(TAKE) MORE(TAKE)
                    PUT(0, 1) PUT(2, 3) PUT(4, 5) PUT(6, 7) PUT(8, 9) PUT(10, 11) PUT(12, 13) PUT(14, 15)
                    q = v_i32_shr_b(q, 16);
                }
            }
        } else {
            bins = 0; end = (xv + 255) & ~255;
            n0 = NEG; n1 = NEG; n2 = NEG; n3 = NEG; nv = xv; nt = xt;
            for (int jg = 0; jg < end; jg += 2048) {
                const int ch = jg / C, je = jg + 2048 < end ? jg + 2048 : end;
                WORDS(qn, nv, nt, jg >> 11)
                AT(c0, c1, c2, c3, row, ch, jg - ch * C)
                for (int j = jg; j < je; j += 256) { const int64 col = lane + j; S1(nv) }
            }
            m = NEXT_MAX(); a0 = 0; a1 = 0; a2 = 0; a3 = 0;
            for (int jg = 0; jg < end; jg += 2048) {
                const int ch = jg / C, je = jg + 2048 < end ? jg + 2048 : end;
                WORDS(qx, xv, xt, jg >> 11)
                AT(d0, d1, d2, d3, row, ch, jg - ch * C)
                int5 o0 = {jg, row, 0, 0, 0}, o1 = {jg + 128, row, 0, 0, 0};
                for (int j = jg; j < je; j += 256) { const int64 col = lane + j; S2(xv) }
            }
        }
        float128 zz; zz.v1 = 0.f; zz.v2 = 0.f;
        for (int j = end; j < L; j += 128) { int5 oc = {j, row, 0, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(zz)); }
        v_f32_st_tnsr(sc, stats, m); sc[1] = 1;
        v_f32_st_tnsr(sc, stats, ESUM_END(v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3)), bins > 0 ? bins : end >> 6, P8, P4, P2, P1));
    }
#else
    n0 = NEG; n1 = NEG; n2 = NEG; n3 = NEG;
    ROW(nv, nt, row0)
    for (int jg = 0; jg < jmax; jg += 2048) {
        const int ch = jg / C, je = jg + 2048 < jmax ? jg + 2048 : jmax;
        WORDS(qn, nv, nt, jg >> 11)
        AT(c0, c1, c2, c3, row0, ch, jg - ch * C)
        for (int j = jg; j < je; j += 256) { const int64 col = lane + j; S1(nv) }
    }
    for (int row = row0; row < row1; ++row) {
        m = NEXT_MAX(); xv = nv; xt = nt;
        n0 = NEG; n1 = NEG; n2 = NEG; n3 = NEG;
        a0 = 0; a1 = 0; a2 = 0; a3 = 0;
        const int more = row + 1 < row1;
        if (more) ROW(nv, nt, row + 1)
        for (int jg = 0; jg < jmax; jg += 2048) {
            const int ch = jg / C, je = jg + 2048 < jmax ? jg + 2048 : jmax;
            WORDS(qx, xv, xt, jg >> 11)
            AT(d0, d1, d2, d3, row, ch, jg - ch * C)
            int5 o0 = {jg, row, 0, 0, 0}, o1 = {jg + 128, row, 0, 0, 0};
            if (more) {
                WORDS(qn, nv, nt, jg >> 11)
                AT(c0, c1, c2, c3, row + 1, ch, jg - ch * C)
                for (int j = jg; j < je; j += 256) { const int64 col = lane + j; S1(nv) S2(xv) }
            } else {
                for (int j = jg; j < je; j += 256) { const int64 col = lane + j; S2(xv) }
            }
        }
        float128 zz; zz.v1 = 0.f; zz.v2 = 0.f;
        for (int j = jmax; j < L; j += 128) { int5 oc = {j, row, 0, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(zz)); }
        int5 sc = {0, 0, row, 0, 0};
        v_f32_st_tnsr(sc, stats, m); sc[1] = 1;
        v_f32_st_tnsr(sc, stats, ESUM_END(v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3)), jmax >> 6, P8, P4, P2, P1));
    }
#endif
}
