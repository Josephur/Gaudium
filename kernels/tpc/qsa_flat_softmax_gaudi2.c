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

void main(tensor scores, tensor cursor, tensor qsel, tensor P, tensor stats, int T, int dense)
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
}
