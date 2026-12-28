// gdp_prep_gaudi2.c: depthwise causal conv (kernel 4, no bias) + SiLU over [Q | K | V],
// then L2-norm of Q (scaled by 1/sqrt(128)) and K (3 Householder steps), projected onto the gdn_grid.h grid.
//
// Channel layout of qkv bf16 {704*H, T} (all runtime H even, <= 64):
//   [0,           128*H):  Q (H blocks of 128)
//   [128*H,       512*H):  K (3*H blocks of 128, checkpoint order (h, m))
//   [512*H,       704*H):  V (3*H/2 paired blocks of 128 = 3*H sub-heads of 64, checkpoint order (h, m))
// conv_w bf16 {704*H, 4}: tap 0 = x[-3], tap 3 = current x[0] (exact checkpoint BF16, zero host reordering!).
// Internally, 128-ch blocks of Q and K run in hardware (even, odd) lane order; V pairs of two 64-ch sub-heads
// are split via two dual-group moves so each 64-ch V sub-head has even channels in DG 0..1 and odd channels in DG 2..3
// (matching gdp_post_gaudi2.c, which restores exact linear BF16 order).
//
// Builds:
//   plain:      cs_in {704*H, 3} -> cs_out {704*H, 3}, row-major q {128,H,T}, k {128,3,H,T}, v {64,3,H,T}
//   -DGDP_SIDES: two-sided conv ring cs {704*H, 3, 2*R} + slot {2} ([read_slot, valid]): reads one side, writes checkpoints 0..Te-1 to the other (no read-back!).
//   -DGDP_JOINT: chunk-16 MME operands kq {128, 64, H, n}, v {64, 64, H, n} (rows 0..47 = k/v, 48..63 = q / 0), padded rows = 0.
// Scalars: T, H. Index space: {11 * H / 2} (one 128-ch block per point, balanced Q/K/V interleaving).
//
// How the rows are computed: every (block, row) of the core is one item of a single line, block after block, cut into tiles
// of 16 items. A tile runs in two passes, so that each pass uses one table function alone and the sigmoid's and the root's
// tables never alternate inside a tile (a core keeps one table at hand; see gdp_prep_wide_gaudi2.c for what alternating cost):
//   pass 1 (sigmoid): five items are under way in every turn: one is loaded, converted and gets its conv sum, the one
//          before it the sigmoid's table entries, then the polynomial and the sign, then the sigmoid's end and SiLU, and
//          the fifth goes to its place of the tile in local memory. A ring of four items in local memory holds x for the
//          conv sums of the next rows and the conv sum for the steps two and three turns later.
//   pass 2 (inverse root): the sums of squares of the tile's 16 items are folded together (tree16, as gdp_prepjb), so the
//          tile takes one inverse root; then, item by item, Q and K on the grid and the two V sub-heads go out.
// One row of a block alone (a decode step) is as dense as a long tile, and a core changes tables twice per 16 blocks
// there, not twice per block. Every value is formed by the same operations in the same order as one row at a time.

#include "gdn_grid.h"

#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

// Split 128-ch (even in v1, odd in v2) into two 64-ch V sub-heads (each: even in DG 0..1, odd in DG 2..3).
static inline float64 vsub_lo(float64 ev, float64 od) {
    return v_f32_mov_dual_group_all_b(od, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), ev);
}
static inline float64 vsub_hi(float64 ev, float64 od) {
    return v_f32_mov_dual_group_all_b(ev, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), od);
}

// Local memory, 14 KiB of the 16 KiB a kernel with table functions has: the ring of the last four items (x and the conv sum,
// 2 halves each), what pass 2 folds with (so pass 1 has the registers), and the SiLU results of a tile's 16 items (2
// halves each). In scalar memory: the shuffle pattern of each of a tile's 16 lanes.
__local__ float64 XH[16];
__local__ uint64 KB[4];
__local__ uchar256 KP[4];
__local__ float64 YV[32];
__local__ int LPT[16];
// the lane of item r in the folded sums: its bits in reverse
#define LANE4(r_) ((int)((0x80u | (((r_) & 1u) << 5) | (((r_) & 2u) << 1) | (((r_) & 4u) >> 1) | (((r_) & 8u) >> 3)) * 0x01010101u))

static inline float64 dg2(float64 a) {
    float64 r = MOVDG_ALL(a, 1, 2, 3, 0, a); a = a + r;
    r = MOVDG_ALL(a, 2, 3, 0, 1, a); a = a + r;
    return a;
}
// One level of the fold of two groups of rows: the lanes whose bit is 0 keep A's rows, the others B's.
static inline float64 tstep(float64 A, float64 B, uint64 bit, uchar256 pat) {
    float64 p = v_f32_sel_eq_u32_b(bit, 0, A, B);
    float64 q = v_f32_sel_eq_u32_b(bit, 0, B, A);
    q = v_f32_shuffle_b(q, pat, 0, q);
    return p + q;
}
// The squares of an item's 128 channels, summed over the four dual groups (the sum is a product, a product and an add).
#define LEAF(r_) ({ const float64 ya_ = YV[2 * (r_)], yb_ = YV[2 * (r_) + 1]; \
    dg2(v_f32_add_b(v_f32_mul_b(yb_, yb_), v_f32_mul_b(ya_, ya_))); })
#define TREE8(r_) ({ \
    const float64 a8_0_ = tstep(LEAF((r_) + 0), LEAF((r_) + 1), b3, P8), a8_1_ = tstep(LEAF((r_) + 2), LEAF((r_) + 3), b3, P8); \
    const float64 a4_0_ = tstep(a8_0_, a8_1_, b2, P4); \
    const float64 a8_2_ = tstep(LEAF((r_) + 4), LEAF((r_) + 5), b3, P8), a8_3_ = tstep(LEAF((r_) + 6), LEAF((r_) + 7), b3, P8); \
    const float64 a4_1_ = tstep(a8_2_, a8_3_, b2, P4); \
    tstep(a4_0_, a4_1_, b1, P2); })
#define LOCAL(arr_, i_) ((unsigned)&arr_[0] + 256u * (unsigned)(i_))

#ifdef GDP_SIDES
#define CS_IN cs
void main(tensor qkv, tensor conv_w, tensor slot, tensor q_out, tensor k_out, tensor v_out, tensor cs, int T, int H)
#elif defined(GDP_JOINT)
#define CS_IN cs_in
void main(tensor qkv, tensor conv_w, tensor cs_in, tensor slot, tensor kq_out, tensor v_out, tensor cs_out, int T, int H)
#else
#define CS_IN cs_in
void main(tensor qkv, tensor conv_w, tensor cs_in, tensor slot, tensor q_out, tensor k_out, tensor v_out, tensor cs_out, int T, int H)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0}, c1 = {1, 0, 0, 0, 0};
    const int nv = s_i32_ld_g(gen_addr(c1, slot));
    const int Te = (nv > 0 && nv < T) ? nv : T;
#ifdef GDP_SIDES
    const int slot_in = s_i32_ld_g(gen_addr(zc, slot));
    const int side = get_dim_size(cs, 2) >> 1;
    const int other = slot_in < side ? side : 0;
#else
    const int slot_in = 0;
    (void)zc;
#endif
    {
        const uchar256 lid8 = read_lane_id_1b_b();
        const uchar256 l16 = (lid8 >> 2) & 15;
        KP[0] = xor_pat(l16, 8); KP[1] = xor_pat(l16, 4); KP[2] = xor_pat(l16, 2); KP[3] = xor_pat(l16, 1);
        const uint64 lid = read_lane_id_4b_b();
        KB[0] = lid & 8; KB[1] = lid & 4; KB[2] = lid & 2; KB[3] = lid & 1;
        LPT[0] = LANE4(0u); LPT[1] = LANE4(1u); LPT[2] = LANE4(2u); LPT[3] = LANE4(3u);
        LPT[4] = LANE4(4u); LPT[5] = LANE4(5u); LPT[6] = LANE4(6u); LPT[7] = LANE4(7u);
        LPT[8] = LANE4(8u); LPT[9] = LANE4(9u); LPT[10] = LANE4(10u); LPT[11] = LANE4(11u);
        LPT[12] = LANE4(12u); LPT[13] = LANE4(13u); LPT[14] = LANE4(14u); LPT[15] = LANE4(15u);
    }
    const float eps = 1e-6f, qscale = 0.08838834764831845f; // 1/sqrt(128)
    const float64 z0 = 0.f;
    const float64 h05 = 0.5f;
    const uint64 nan_bits = 0x7fffffff;

    // Total 128-ch blocks = 11 * H / 2: group of 11 blocks per head-pair (2 Q, 6 K, 3 V) for balanced TPC work.
    const int first = idx[0], blocks = isz[0];
    const int total = blocks * Te;

    // The item pass 1 loads next (C) and the item pass 2 takes next (P): head pair, block of its 11, row.
    int pgC = first / 11, remC = first - 11 * pgC, tC = 0;
    int pgP = pgC, remP = remC, tP = 0;
// The cursor moves one item on.
#define ADV(pg_, rem_, t_) { \
    const int t1_ = (t_) + 1; const bool w_ = t1_ >= Te; \
    t_ = w_ ? 0 : t1_; \
    const int r1_ = (rem_) + 1; const bool o_ = w_ & (r1_ == 11); \
    int rn_ = w_ ? r1_ : (rem_); rn_ = o_ ? 0 : rn_; rem_ = rn_; \
    pg_ = o_ ? (pg_) + 1 : (pg_); }
    // Where the turn's item is: its x and weights, the conv state for the rows the block does not have before it, and
    // where its own conv state goes.
    int5 xc = {0, 0, 0, 0, 0};
    int5 wc3 = {0, 3, 0, 0, 0}, wc2 = {0, 2, 0, 0, 0}, wc1 = {0, 1, 0, 0, 0}, wc0 = {0, 0, 0, 0, 0};
    int5 s1a = {0, 2, slot_in, 0, 0}, s1b = {0, 2, slot_in, 0, 0};
    int5 s2a = {0, 0, slot_in, 0, 0}, s2b = {0, 0, slot_in, 0, 0};
    int5 s3a = {0, 0, slot_in, 0, 0}, s3b = {0, 0, slot_in, 0, 0};
    int5 ka = {0, 0, 0, 0, 0}, kb = {0, 0, 0, 0, 0};
#ifdef GDP_SIDES
#define CS_AT(t_) { const int sl_ = other + (t_); ka[2] = sl_; kb[2] = sl_; }
#else
#define CS_AT(t_)
    const int Tl = Te - 1;
#endif
#define SETUP_C { \
    const bool kq_ = remC < 2, kk_ = remC < 8; \
    int ja_ = 3; ja_ = kk_ ? 6 : ja_; ja_ = kq_ ? 2 : ja_; \
    int jb_ = 4 * H - 8; jb_ = kk_ ? H - 2 : jb_; jb_ = kq_ ? 0 : jb_; \
    const int ca_ = (ja_ * pgC + remC + jb_) << 7, cb_ = ca_ + 64; \
    const int t2_ = tC + 1, row2_ = t2_ < 2 ? t2_ : 2, row3_ = tC < 2 ? tC : 2; \
    xc[0] = ca_; xc[1] = tC; wc3[0] = ca_; wc2[0] = ca_; wc1[0] = ca_; wc0[0] = ca_; \
    s1a[0] = ca_; s1b[0] = cb_; s2a[0] = ca_; s2b[0] = cb_; s3a[0] = ca_; s3b[0] = cb_; \
    s2a[1] = row2_; s2b[1] = row2_; s3a[1] = row3_; s3b[1] = row3_; \
    ka[0] = ca_; kb[0] = cb_; ka[1] = 0; kb[1] = 0; \
    CS_AT(tC) }
    SETUP_C
    // The places in the ring of the three items before the turn's (hA the last one) and of the turn's own.
    unsigned hA = LOCAL(XH, 12), hB = LOCAL(XH, 8), hC = LOCAL(XH, 4), hD = LOCAL(XH, 0);

// v_sigmoid_f32 of both halves, cut in three (from gdp_prep_wide_gaudi2.c; bit-identical for every input).
// The table entries and the start of the polynomial:
#define ST_TAB { \
    const float128 x_ = v_f32_mul_x2_b(c2, h05, h05); \
    a3a = v_f32_abs_b(x_.v1, 0, 0, 1, 0); a3b = v_f32_abs_b(x_.v2, 0, 0, 1, 0); \
    const uint64_float64_pair_t ta_ = v_f32_get_lut_entry_and_interval_start_b(a3a, 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0); \
    const uint64_float64_pair_t tb_ = v_f32_get_lut_entry_and_interval_start_b(a3b, 17, e_func_variant_tanh << 13, (uint64_float64_pair_t){0}, 1, 0); \
    va = a3a - ta_.v2; vb = a3b - tb_.v2; \
    k0a = v_f32_lookup_1c(ta_.v1, e_fp32_tanh, SW_BV32, 0, 1, 0); k0b = v_f32_lookup_1c(tb_.v1, e_fp32_tanh, SW_BV32, 0, 1, 0); \
    const float64_pair_t la_ = v_f32_lookup_2c(ta_.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0); \
    const float64_pair_t lb_ = v_f32_lookup_2c(tb_.v1, e_fp32_tanh, SW_BV32, (float64_pair_t){0}, 1, 0); \
    pa = v_f32_mac_b(la_.v2, va, la_.v1, 0, 1, 0); pb = v_f32_mac_b(lb_.v2, vb, lb_.v1, 0, 1, 0); }
// The end of the polynomial, times |x / 2| below 1, the two limits, the sign of the conv sum (ca_, cb_). It works on a
// copy of |x / 2|, so the table step of the same turn can write the next item's at once:
#define ST_POLY(ca_, cb_) { \
    const float64 aa_ = v_f32_mov_b(a3a, 0, a3a, 1, 0), ab_ = v_f32_mov_b(a3b, 0, a3b, 1, 0); \
    const float64 qa_ = v_f32_mac_b(pa, va, k0a, 0, 1, 0), qb_ = v_f32_mac_b(pb, vb, k0b, 0, 1, 0); \
    r1 = v_f32_sel_less_f32_b(aa_, 1.0f, qa_ * aa_, qa_, 0, 0, 1, 0); \
    r2 = v_f32_sel_less_f32_b(ab_, 1.0f, qb_ * ab_, qb_, 0, 0, 1, 0); \
    r1 = v_f32_sel_geq_f32_b(aa_, 8.0f, 0.999999881f, r1, 0, 0, 1, 0); r2 = v_f32_sel_geq_f32_b(ab_, 8.0f, 0.999999881f, r2, 0, 0, 1, 0); \
    r1 = v_f32_sel_geq_f32_b(aa_, 9.0f, 1.0f, r1, 0, 0, 1, 0); r2 = v_f32_sel_geq_f32_b(ab_, 9.0f, 1.0f, r2, 0, 0, 1, 0); \
    r1 = v_f32_form_fp_num_b(r1, ca_, r1, 0x0, 0, 1, 0); r2 = v_f32_form_fp_num_b(r2, cb_, r2, 0x0, 0, 1, 0); \
    r1 = v_f32_sel_grt_u32_b(*((uint64*)&aa_), 0x7f800000, *((float64*)&nan_bits), r1, 0, 0, 1, 0); \
    r2 = v_f32_sel_grt_u32_b(*((uint64*)&ab_), 0x7f800000, *((float64*)&nan_bits), r2, 0, 0, 1, 0); }
// The sigmoid's end and SiLU (ca_, cb_: the conv sum):
#define ST_END(ca_, cb_) { \
    const float64 g1_ = v_f32_mac_b(r1, h05, h05, 0, 1, 0), g2_ = v_f32_mac_b(r2, h05, h05, 0, 1, 0); \
    s5 = v_f32_mul_x2_b(pair(ca_, cb_), g1_, g2_); }
// The conv sum of the item at at_ of the ring.
#define SUM_AT(n_, at_) const unsigned n_##p_ = (at_) + 512; const float64 n_##a = v_f32_ld_l_v_b(n_##p_), n_##b = v_f32_ld_l_v_b(n_##p_ + 256);
// Item k_ of the tile is through (none where k_ is below 0).
#define ITEM_OUT(k_) { const int ko_ = (k_); const unsigned at_ = LOCAL(YV, 2 * (ko_ > 0 ? ko_ : 0)); \
    v_f32_st_l_v(at_, s5.v1, 0, ko_ >= 0, 0); v_f32_st_l_v(at_ + 256, s5.v2, 0, ko_ >= 0, 0); }

    for (int done = 0; done < total; done += 16) {
        const int cnt = total - done < 16 ? total - done : 16;

        // Pass 1. What a step leaves for the next one in the turn after it (nothing is under way when a tile begins; what
        // the first turns work on is stored nowhere).
        float128 c2 = {z0, z0}, s5 = {z0, z0};
        float64 a3a = z0, a3b = z0, va = z0, vb = z0, r1 = z0, r2 = z0;
        float64 k0a = z0, k0b = z0, pa = z0, pb = z0;
        // The item of four turns ago goes to yv (no item in the first four turns).
        unsigned yv = LOCAL(YV, 0) - 2048u;
#pragma nounroll
        for (int i = 0; i < cnt; ++i) {
            // what the ring has of the three items before: x for the conv sum, the conv sum for the later steps
            float64 x3a = v_f32_ld_l_v_b(hC), x3b = v_f32_ld_l_v_b(hC + 256);
            const float64 cCa = v_f32_ld_l_v_b(hC + 512), cCb = v_f32_ld_l_v_b(hC + 768);
            float64 x2a = v_f32_ld_l_v_b(hB), x2b = v_f32_ld_l_v_b(hB + 256);
            const float64 cBa = v_f32_ld_l_v_b(hB + 512), cBb = v_f32_ld_l_v_b(hB + 768);
            float64 x1a = v_f32_ld_l_v_b(hA), x1b = v_f32_ld_l_v_b(hA + 256);
            // this turn's item, and the conv state for the rows its block does not have before it
            const bool p1 = tC < 1, p2 = tC < 2, p3 = tC < 3;
            const bfloat128 raw = v_bf16_ld_tnsr_b(xc, qkv);
            const bfloat128 w3r = v_bf16_ld_tnsr_b(wc3, conv_w), w2r = v_bf16_ld_tnsr_b(wc2, conv_w);
            x1a = v_f32_ld_tnsr_b(s1a, CS_IN, 0, x1a, p1, 0); x1b = v_f32_ld_tnsr_b(s1b, CS_IN, 0, x1b, p1, 0);
            const bfloat128 w1r = v_bf16_ld_tnsr_b(wc1, conv_w);
            x2a = v_f32_ld_tnsr_b(s2a, CS_IN, 0, x2a, p2, 0); x2b = v_f32_ld_tnsr_b(s2b, CS_IN, 0, x2b, p2, 0);
            const bfloat128 w0r = v_bf16_ld_tnsr_b(wc0, conv_w);
            x3a = v_f32_ld_tnsr_b(s3a, CS_IN, 0, x3a, p3, 0); x3b = v_f32_ld_tnsr_b(s3b, CS_IN, 0, x3b, p3, 0);
            v_f32_st_l_v(yv, s5.v1, 0, i >= 4, 0); v_f32_st_l_v(yv + 256, s5.v2, 0, i >= 4, 0);
            ST_END(cCa, cCb) ST_POLY(cBa, cBb) ST_TAB
            // the conv sum, the conv state, x and the sum into the ring
            const float128 xf = v_convert_bf16_to_f32_all_b(raw);
            float128 y = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(w3r), xf.v1, xf.v2);
            y = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(w2r), x1a, x1b, y, 0, 1, 0);
            y = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(w1r), x2a, x2b, y, 0, 1, 0);
            y = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(w0r), x3a, x3b, y, 0, 1, 0);
#ifdef GDP_SIDES
            v_f32_st_tnsr(ka, cs, x2a); v_f32_st_tnsr(kb, cs, x2b);
            ka[1] = 1; kb[1] = 1;
            v_f32_st_tnsr(ka, cs, x1a); v_f32_st_tnsr(kb, cs, x1b);
            ka[1] = 2; kb[1] = 2;
            v_f32_st_tnsr(ka, cs, xf.v1); v_f32_st_tnsr(kb, cs, xf.v2);
#else
            // (the conv state behind the block's last valid row)
            const bool last = tC == Tl;
            v_f32_st_tnsr(ka, cs_out, x2a, 0, last, 0); v_f32_st_tnsr(kb, cs_out, x2b, 0, last, 0);
            ka[1] = 1; kb[1] = 1;
            v_f32_st_tnsr(ka, cs_out, x1a, 0, last, 0); v_f32_st_tnsr(kb, cs_out, x1b, 0, last, 0);
            ka[1] = 2; kb[1] = 2;
            v_f32_st_tnsr(ka, cs_out, xf.v1, 0, last, 0); v_f32_st_tnsr(kb, cs_out, xf.v2, 0, last, 0);
#endif
            c2 = y;
            v_f32_st_l_v(hD, xf.v1); v_f32_st_l_v(hD + 256, xf.v2);
            v_f32_st_l_v(hD + 512, y.v1); v_f32_st_l_v(hD + 768, y.v2);
            // the next turn
            { const unsigned h_ = hC; hC = hB; hB = hA; hA = hD; hD = h_; }
            yv += 512;
            ADV(pgC, remC, tC)
            SETUP_C
        }
        // The four items still under way take the rest of their steps.
        {
            SUM_AT(sC, hC) SUM_AT(sB, hB) SUM_AT(sA, hA)
            ITEM_OUT(cnt - 4) ST_END(sCa, sCb) ST_POLY(sBa, sBb) ST_TAB
            ITEM_OUT(cnt - 3) ST_END(sBa, sBb) ST_POLY(sAa, sAb)
            ITEM_OUT(cnt - 2) ST_END(sAa, sAb)
            ITEM_OUT(cnt - 1)
        }

        // Pass 2: one inverse root for the tile's items. The places of the tile no item has are zero.
        for (int r = cnt; r < ((cnt + 7) & ~7); ++r) { YV[2 * r] = z0; YV[2 * r + 1] = z0; }
        const uint64 b3 = KB[0], b2 = KB[1], b1 = KB[2], b0 = KB[3];
        const uchar256 P8 = KP[0], P4 = KP[1], P2 = KP[2], P1 = KP[3];
        const float64 a2_0 = TREE8(0);
        float64 a2_1 = z0;
        for (int g = 8; g < cnt; g += 8) a2_1 = TREE8(g);
        const float64 rs16 = v_rsqrt_f32(tstep(a2_0, a2_1, b0, P1) + eps);
        {
            // Two items are under way in a turn: one gets its inverse root (with Q's scale), the one before it (block remB
            // of its head pair; 100: none) goes out.
            int remB = 100;
            unsigned yb = LOCAL(YV, 0);
            float64 rsA = rs16;
#ifdef GDP_JOINT
            int5 oa = {0, 0, 0, 0, 0}, ob = {64, 0, 0, 0, 0};
#define P2_OUT { \
            const bool bqk_ = remB < 8, bv_ = (unsigned)(remB - 8) < 3u; \
            const float64 ya_ = v_f32_ld_l_v_b(yb), yo_ = v_f32_ld_l_v_b(yb + 256); \
            const float128 prod_ = grid_products(pair(ya_, yo_), rsA); \
            v_f32_st_tnsr(oa, kq_out, prod_.v1, 0, bqk_, 0); v_f32_st_tnsr(ob, kq_out, prod_.v2, 0, bqk_, 0); \
            v_f32_st_tnsr(v0c, v_out, vsub_lo(ya_, yo_), 0, bv_, 0); v_f32_st_tnsr(v1c, v_out, vsub_hi(ya_, yo_), 0, bv_, 0); }
#else
            int5 qa = {0, 0, 0, 0, 0}, qb = {64, 0, 0, 0, 0}, kac = {0, 0, 0, 0, 0}, kbc = {64, 0, 0, 0, 0};
#define P2_OUT { \
            const bool bq_ = remB < 2, bk_ = (unsigned)(remB - 2) < 6u, bv_ = (unsigned)(remB - 8) < 3u; \
            const float64 ya_ = v_f32_ld_l_v_b(yb), yo_ = v_f32_ld_l_v_b(yb + 256); \
            const float128 prod_ = grid_products(pair(ya_, yo_), rsA); \
            v_f32_st_tnsr(qa, q_out, prod_.v1, 0, bq_, 0); v_f32_st_tnsr(qb, q_out, prod_.v2, 0, bq_, 0); \
            v_f32_st_tnsr(kac, k_out, prod_.v1, 0, bk_, 0); v_f32_st_tnsr(kbc, k_out, prod_.v2, 0, bk_, 0); \
            v_f32_st_tnsr(v0c, v_out, vsub_lo(ya_, yo_), 0, bv_, 0); v_f32_st_tnsr(v1c, v_out, vsub_hi(ya_, yo_), 0, bv_, 0); }
#endif
            int5 v0c = {0, 0, 0, 0, 0}, v1c = {0, 0, 0, 0, 0};
#pragma nounroll
            for (int k = 0; k < cnt; ++k) {
                P2_OUT
                {
                    const uint64 l4 = (unsigned)LPT[k];
                    const uchar256 lp = *(const uchar256*)&l4;
                    const float64 rs = v_f32_shuffle_b(rs16, lp, 0, rs16);
                    rsA = v_f32_mul_b(rs, qscale, 0, rs, remP < 2, 0);
                }
                // the next turn: item k goes out
                remB = remP;
                yb = LOCAL(YV, 2 * k);
                const int pg2 = 2 * pgP, pg3 = pg2 + 1;
                const int qh = pg2 + remP;
                const bool kd = remP >= 5;
                int ks = remP - 2; ks = kd ? remP - 5 : ks;
                const int kh = kd ? pg3 : pg2;
                const int e = remP - 8;
                const bool g2 = e == 2, g1 = e >= 1;
                const int v_h0 = g2 ? pg3 : pg2, v_h1 = g1 ? pg3 : pg2;
                int v_m0 = 2 * e; v_m0 = g2 ? 1 : v_m0;
                int v_m1 = 1; v_m1 = g1 ? 2 * e - 2 : v_m1;
#ifdef GDP_JOINT
                const bool isq = remP < 2;
                const int ch = tP >> 4, rt = tP & 15, r3 = 3 * rt;
                int od1 = r3 + ks; od1 = isq ? 48 + rt : od1;
                const int od2 = isq ? qh : kh;
                oa[1] = od1; ob[1] = od1; oa[2] = od2; ob[2] = od2; oa[3] = ch; ob[3] = ch;
                const int vd0 = r3 + v_m0, vd1 = r3 + v_m1;
                v0c[1] = vd0; v0c[2] = v_h0; v0c[3] = ch; v1c[1] = vd1; v1c[2] = v_h1; v1c[3] = ch;
#else
                qa[1] = qh; qb[1] = qh; qa[2] = tP; qb[2] = tP;
                kac[1] = ks; kbc[1] = ks; kac[2] = kh; kbc[2] = kh; kac[3] = tP; kbc[3] = tP;
                v0c[1] = v_m0; v0c[2] = v_h0; v0c[3] = tP; v1c[1] = v_m1; v1c[2] = v_h1; v1c[3] = tP;
#endif
                ADV(pgP, remP, tP)
            }
            // the tile's last item
            P2_OUT
        }
    }

    // Clear any padded rows [Te, T) and (in JOINT mode) v rows 48..63 of every chunk so no stale workspace data leaks.
#ifndef GDP_JOINT
    if (Te < T)
#endif
    for (int jj = idx[0]; jj < idx[0] + isz[0]; ++jj) {
        const int pair_g = jj / 11;
        const int rm = jj - 11 * pair_g;
        int j; // logical 128-ch block index in [0, 11*H/2)
        if (rm < 2)      j = 2 * pair_g + rm;                        // Q: [0, H)
        else if (rm < 8) j = H + 6 * pair_g + (rm - 2);              // K: [H, 4*H)
        else             j = 4 * H + 3 * pair_g + (rm - 8);          // V: [4*H, 11*H/2)
        const int kind = (j < H) ? 0 : (j < 4 * H) ? 1 : 2;
        const int q_head = j;
        const int k_sub = j - H;
        const int k_head = k_sub / 3, k_step = k_sub - 3 * k_head;
        const int v_blk = j - 4 * H;
        const int v_s0 = 2 * v_blk, v_s1 = v_s0 + 1;
        const int v_h0 = v_s0 / 3, v_m0 = v_s0 - 3 * v_h0;
        const int v_h1 = v_s1 / 3, v_m1 = v_s1 - 3 * v_h1;
        for (int tp = Te; tp < T; ++tp) {
#ifdef GDP_JOINT
            const int ch = tp >> 4, rt = tp & 15;
            if (kind == 2) {
                const int5 o0 = {0, 3 * rt + v_m0, v_h0, ch, 0};
                const int5 o1c = {0, 3 * rt + v_m1, v_h1, ch, 0};
                v_f32_st_tnsr(o0, v_out, z0);
                v_f32_st_tnsr(o1c, v_out, z0);
            } else {
                int5 oc = {0, (kind == 0) ? (48 + rt) : (3 * rt + k_step), (kind == 0) ? q_head : k_head, ch, 0};
                v_f32_st_tnsr(oc, kq_out, z0); oc[0] = 64; v_f32_st_tnsr(oc, kq_out, z0);
            }
#else
            if (kind == 0) {
                int5 oc = {0, q_head, tp, 0, 0};
                v_f32_st_tnsr(oc, q_out, z0); oc[0] = 64; v_f32_st_tnsr(oc, q_out, z0);
            } else if (kind == 1) {
                int5 oc = {0, k_step, k_head, tp, 0};
                v_f32_st_tnsr(oc, k_out, z0); oc[0] = 64; v_f32_st_tnsr(oc, k_out, z0);
            } else {
                const int5 o0 = {0, v_m0, v_h0, tp, 0};
                const int5 o1c = {0, v_m1, v_h1, tp, 0};
                v_f32_st_tnsr(o0, v_out, z0);
                v_f32_st_tnsr(o1c, v_out, z0);
            }
#endif
        }
#ifdef GDP_JOINT
        if (kind == 2) {
            const int nch = T >> 4;
            // Clear padded V rows 48..63 for each owned head (sub-step 0 owns clearing its head).
            for (int ch = 0; ch < nch; ++ch) {
                if (v_m0 == 0) {
                    for (int r = 48; r < 64; ++r) { const int5 oc = {0, r, v_h0, ch, 0}; v_f32_st_tnsr(oc, v_out, z0); }
                }
                if (v_m1 == 0) {
                    for (int r = 48; r < 64; ++r) { const int5 oc = {0, r, v_h1, ch, 0}; v_f32_st_tnsr(oc, v_out, z0); }
                }
            }
        }
#endif
    }
}
