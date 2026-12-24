// gaudium_qsa_sp_softmax: gathered sparse attention core of QSA, step 3 of 4: the softmax over
// each row's gathered slots (gaudium_qsa_gather) with per-row statistics, in the form of gaudium_attn_softmax_chunk with one chunk.
//  in0 scores f32 {G, GQ, BT}: q2 . kg^T per batch bt = g*T + t (batch GEMM), slot order of the gather
//  in1 cursor int32 {1}
//  out0 P bf16 {G, GQ, BT}: exp(x - m) at valid slots, 0 elsewhere, in the interleaved order of the chunk softmax (bf16 lane m <- slot
//       m even ? m/2 : 64 + (m-1)/2 of each 128-block), matched by the gather's vg rows
//  out1 stats f32 {64, 2, GQ, BT}: [.][0] = m (row max), [.][1] = s (sum of the valid exp), 64 equal lanes each
//  Valid slots of row t (p = cursor + coff + t, nb = (p + 1) / 4, nsel = min(nb, nblk), ntail = p + 1 - 4 nb):
//      [0, 4 nsel) and [4 nblk, 4 nblk + ntail). The exp is the FASTEXP formula of the chunk softmax (EXPD, max 1 ulp on [-87, 0]).
//  -DGROUPS build: + scalar until. The slots of a row at p < until are groups of eight positions (gaudium_qsa_gather -DGROUPS). A score
//      that is NaN belongs to no position. s is the sum that no order changes (qsa_sum.h).
//  -DNEAR build (with -DWIDE_ROWS): + in2 map int32 {64, 10, BT / 2} and scalar until, P is {GP, GQ, BT} with GP > G (gaudium_qsa_near).
//      A row at p < until has its scores packed, block c of the scores being the first block of group c and the second blocks of the
//      groups that have two behind them all. Its probabilities go where the values lie: group c in slot blocks 32 (c / 16) + c % 16 and + 16.
//      In a row of P these are the low and the high halves of the same four 32-bit lanes. Its sum depends on no order (qsa_sum.h).
//  scalars: T, coff, nblk.   Index space {GQ * BT}: one (head, batch) row per point.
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
#ifdef WIDE_ROWS   // wide prompt widths: the two heads of a row lie together, bt = 2 t + g (qsa_gather_gaudi2.c)
#define ROW_OF(bt) ((bt) >> 1)
#else
#define ROW_OF(bt) ((bt) % T)
#endif
// valid(slot) for the 64 lanes at slot j0
#define VSEL(x_, j0_, fill_) v_f32_sel_less_i32_b(lane + (j0_), va, (x_), v_f32_sel_geq_i32_b(lane + (j0_), tb, v_f32_sel_less_i32_b(lane + (j0_), te, (x_), (fill_)), (fill_)))

// A kernel of more than 32 KiB takes twice as long to fetch, at every launch: the build with two paths repeats no short loop.
#ifdef NEAR
#define ONCE _Pragma("clang loop unroll(disable)")
#else
#define ONCE
#endif
#ifdef NEAR
#include "qsa_sum.h"
#define PAGES 18
__local__ float64 XV[2 * PAGES];
__local__ short128 DV[2 * PAGES + 2];
__local__ int64 MV[9];
void main(tensor scores, tensor cursor, tensor map, tensor P, tensor stats, int T, int coff, int nblk, int until)
#elif defined(GROUPS)
#include "qsa_sum.h"
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int coff, int nblk, int until)
#else
void main(tensor scores, tensor cursor, tensor P, tensor stats, int T, int coff, int nblk)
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
    const int G = get_dim_size(scores, 0), GQ = get_dim_size(scores, 1);
    const float NEG = -1e30f;
    const int tb = 4 * nblk;                       // first tail slot
#ifdef NEAR
    const int PG = get_dim_size(P, 0);
    const uchar256 d4 = (lid8 >> 6) & 3, w4 = (d4 << 2) + ((lid8 >> 4) & 3);      // lane l takes word l / 4 of its 16 lanes' copy of a quarter
    const uchar256 WORD4 = ((w4 & 7) | ((w4 >> 3) << 5)) | 0x80;
    const int64 grp = lane >> 2, twice = (lane & 3) * 0x02020000, at16 = grp | v_i32_shl_b(grp ^ 8, 16);   // block of each half, modulo 16
#else
#define PG G
#endif
    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int bt = pp / GQ, h = pp - bt * GQ, t = ROW_OF(bt);
        const int p = cur + t, nb = (p + 1) >> 2, nsel = nb < nblk ? nb : nblk;
        const int va = 4 * nsel, te = tb + (p + 1 - 4 * nb);
        const int jA = (va + 127) & ~127;          // 128-blocks [0, jA) hold the attended blocks, [tb, G) the tail; the rest is zero
        int5 c = {0, h, bt, 0, 0};
        float64 m0 = NEG, m1 = NEG;
#ifdef NEAR
        if (p < until) {
            // (what the second half needs of the map is on its way before the scores: scalar loads that waited there took longer than all else)
            int5 ec = {0, 9, t, 0, 0}; prefetch((__global__ void*)gen_addr(ec, map)); ec[0] = 32; prefetch((__global__ void*)gen_addr(ec, map));
#pragma unroll
            for (int v = 0; v < 9; ++v) { int5 mc = {0, v, t, 0, 0}; MV[v] = v_i32_ld_tnsr_b(mc, map); }
            const int blocks = nsel + (p + 1 > 4 * nb), E = 4 * blocks;
            // six vectors an iteration, no order in the maximum or the sum: a load to a store is one long chain of operations
#define NOF(j_) ((j_) < G ? (j_) : G - 64)         // (a vector behind the scores counts for nothing, and is not read there)
#define LOAD6(j_) c[0] = NOF(j_); const float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = NOF((j_) + 64); const float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                  c[0] = NOF((j_) + 128); const float64 x2 = v_f32_ld_tnsr_b(c, scores); c[0] = NOF((j_) + 192); const float64 x3 = v_f32_ld_tnsr_b(c, scores); \
                  c[0] = NOF((j_) + 256); const float64 x4 = v_f32_ld_tnsr_b(c, scores); c[0] = NOF((j_) + 320); const float64 x5 = v_f32_ld_tnsr_b(c, scores);
            // NaN: a position of the open block behind the row's own. What holds no position counts as NEG from here on.
#define HAS(x_, j_) v_f32_sel_less_i32_b(lane + (j_), E, v_f32_sel_eq_f32_b((x_), (x_), (x_), NEG), NEG)
            float64 m2 = NEG, m3 = NEG, m4 = NEG, m5 = NEG;
            for (int j = 0; j < E; j += 384) {
                LOAD6(j)
                const float64 y0 = HAS(x0, j), y1 = HAS(x1, j + 64), y2 = HAS(x2, j + 128), y3 = HAS(x3, j + 192), y4 = HAS(x4, j + 256), y5 = HAS(x5, j + 320);
                m0 = v_f32_max_b(m0, y0); m1 = v_f32_max_b(m1, y1); m2 = v_f32_max_b(m2, y2); m3 = v_f32_max_b(m3, y3); m4 = v_f32_max_b(m4, y4); m5 = v_f32_max_b(m5, y5);
                const int v = j >> 6;
                XV[v] = y0; XV[v + 1] = y1; XV[v + 2] = y2; XV[v + 3] = y3; XV[v + 4] = y4; XV[v + 5] = y5;
            }
            const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), v_f32_max_b(m4, m5)), P8, P4, P2, P1);
            int64 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
            int steps = 0;
            // DV[v]: the probabilities of blocks 16 v .. 16 v + 15 of the scores, four lanes a block, in the low halves of the lanes, and in the
            // high halves the same ones two dual groups on: every dual group holds eight blocks (PLACE in qsa_near_gaudi2.c)
#define TERM(v_, e_) const float64 e_ = ({ const float64 _x = XV[v_]; v_f32_sel_grt_f32_b(_x, -1e29f, EXPD(_x - m), 0.f); });
#define PUT(v_, e_) { float128 _q; _q.v1 = e_; _q.v2 = v_f32_mov_dual_group_all_b(e_, 0xFFFFFFFF, 2, 3, 0, 1, WRA, e_); \
                const bfloat128 _b = v_convert_f32_to_bf16_all_b(_q); DV[v_] = *(const short128*)&_b; }
            for (int j = 0; j < E; j += 384) {
                const int v = j >> 6;
                TERM(v, e0) TERM(v + 1, e1) TERM(v + 2, e2) TERM(v + 3, e3) TERM(v + 4, e4) TERM(v + 5, e5)
                ESUM(a0, e0) ESUM(a1, e1) ESUM(a2, e2) ESUM(a3, e3) ESUM(a4, e4) ESUM(a5, e5)
                PUT(v, e0) PUT(v + 1, e1) PUT(v + 2, e2) PUT(v + 3, e3) PUT(v + 4, e4) PUT(v + 5, e5)
                ++steps;
            }
            ec[0] = 40;
            const int groups = s_i32_ld_g(gen_addr(ec, map)), full = (groups + 15) >> 4;
            // Page g of the values: groups 16 g .. 16 g + 15. Their first blocks are the low halves of DV[g], in the high half where a group has
            // only its upper block (word & 8). The second blocks are consecutive ones from groups + word 576 + g on.
#define TAKE(n_, v_) v_i16_shuffle_b(v_, ({ const int64 _l = v_i32_sel_eq_i32_b(_code, n_, _pat, ((n_) - 1) & 1 ? 0x20202020 : 0); *(const uchar256*)&_l; }), 0, 0)
#define PAGE(g_, q_) { const int _g = (g_), _r0 = first##q_ + groups, _at = _r0 >> 4; \
                const int64 _w = v_i32_shuffle_b(v_i32_mov_dual_group_all_b(mv, 0xFFFFFFFF, q_, q_, q_, q_, WRA, mv), WORD4, 0, mv); \
                const short128 _fs = DV[_g]; const int64 _f = *(const int64*)&_fs; \
                const int64 _one = v_i32_sel_eq_i32_b(_w & 8, 0, _f & 0xFFFF, v_i32_shl_b(_f, 16)); \
                /* the sixteen blocks from _r0 on, each at its number modulo 16 */ \
                const short128 _v = v_i16_sel_less_i16_b(*(const short128*)&at16, _r0 - 16 * _at, DV[_at + 1], DV[_at]); \
                const short128 _n = v_i16_mov_dual_group_all_b(_v, 0xFFFFFFFF, 1, 2, 3, 0, WRA, _v); \
                /* no word stands behind the last group: what lies there would lead the lanes beside it to another source */ \
                const int64 _code = v_i32_sel_less_i32_b(grp, groups - 16 * _g, _w & 7, 0), _pat = _w | twice; \
                const short128 _y = (TAKE(1, _v) | TAKE(2, _v)) | (TAKE(3, _n) | TAKE(4, _n)); \
                const int64 _p = v_i32_sel_less_i32_b(grp, groups - 16 * _g, _one | *(const int64*)&_y, 0); \
                int5 _oc = {128 * _g, h, bt, 0, 0}; v_bf16_st_tnsr(_oc, P, *(const bfloat128*)&_p, 0, _g < last, 0); }
            const int whole = (full + 3) & ~3, last = PG >> 7;
#define FIRST(q_) ({ int5 _mc = {g + (q_), 9, t, 0, 0}; const int _x = s_i32_ld_g(gen_addr(_mc, map)); g + (q_) < full ? _x : 0; })
            for (int g = 0; g < whole; g += 4) {  // (a page behind the last group comes out as zeros, one behind the values is not stored)
                const int64 mv = MV[g >> 2];
                const int first0 = FIRST(0), first1 = FIRST(1), first2 = FIRST(2), first3 = FIRST(3);
                PAGE(g, 0) PAGE(g + 1, 1) PAGE(g + 2, 2) PAGE(g + 3, 3)
            }
            const bfloat128 none = 0;
            ONCE for (int j = 128 * whole; j < PG; j += 128) { int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, none); }
            a0 = v_i32_add_b(v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3)), v_i32_add_b(a4, a5));
            int5 sg = {0, 0, h, bt, 0};
            v_f32_st_tnsr(sg, stats, m); sg[1] = 1;
            v_f32_st_tnsr(sg, stats, ESUM_END(a0, 6 * steps, P8, P4, P2, P1));
            continue;
        }
#endif
#ifdef GROUPS
        if (p < until) {
            // six vectors an iteration, no order in the maximum or the sum: a load to a store is one long chain of operations
            const int E = SLOT_END(p, G);
#define LOAD6(j_) c[0] = (j_); const float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 64; const float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                  c[0] = (j_) + 128; const float64 x2 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 192; const float64 x3 = v_f32_ld_tnsr_b(c, scores); \
                  c[0] = (j_) + 256; const float64 x4 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 320; const float64 x5 = v_f32_ld_tnsr_b(c, scores);
#define HAS(x_, y_, none_) v_f32_sel_eq_f32_b((x_), (x_), (y_), (none_))
            float64 m2 = NEG, m3 = NEG, m4 = NEG, m5 = NEG;
            for (int j = 0; j < E; j += 384) {
                LOAD6(j)
                m0 = v_f32_max_b(m0, HAS(x0, x0, NEG)); m1 = v_f32_max_b(m1, HAS(x1, x1, NEG)); m2 = v_f32_max_b(m2, HAS(x2, x2, NEG));
                m3 = v_f32_max_b(m3, HAS(x3, x3, NEG)); m4 = v_f32_max_b(m4, HAS(x4, x4, NEG)); m5 = v_f32_max_b(m5, HAS(x5, x5, NEG));
            }
            const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), v_f32_max_b(m4, m5)), P8, P4, P2, P1);
            int64 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
            for (int j = 0; j < E; j += 384) {
                LOAD6(j)
                const float64 e0 = HAS(x0, EXPD(x0 - m), 0.f), e1 = HAS(x1, EXPD(x1 - m), 0.f), e2 = HAS(x2, EXPD(x2 - m), 0.f);
                const float64 e3 = HAS(x3, EXPD(x3 - m), 0.f), e4 = HAS(x4, EXPD(x4 - m), 0.f), e5 = HAS(x5, EXPD(x5 - m), 0.f);
                ESUM(a0, e0) ESUM(a1, e1) ESUM(a2, e2) ESUM(a3, e3) ESUM(a4, e4) ESUM(a5, e5)
                float128 pa; pa.v1 = e0; pa.v2 = e1; float128 pb; pb.v1 = e2; pb.v2 = e3; float128 pc; pc.v1 = e4; pc.v2 = e5;
                int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa));
                oc[0] = j + 128; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pb));
                oc[0] = j + 256; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pc));
            }
            const bfloat128 none = 0;
            for (int j = E; j < G; j += 128) { int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, none); }
            a0 = v_i32_add_b(v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3)), v_i32_add_b(a4, a5));
            int5 sg = {0, 0, h, bt, 0};
            v_f32_st_tnsr(sg, stats, m); sg[1] = 1;
            v_f32_st_tnsr(sg, stats, ESUM_END(a0, E >> 6, P8, P4, P2, P1));
            continue;
        }
#endif
#ifdef SP_BASE   // the first form of this kernel (A/B builds): one 128-block per iteration, every lane through the validity selects
        for (int j = 0; j < G; j += 128) {
            if (j >= jA && j < tb) continue;
            c[0] = j; float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores);
            m0 = v_f32_max_b(m0, VSEL(x0, j, NEG)); m1 = v_f32_max_b(m1, VSEL(x1, j + 64, NEG));
        }
        const float64 m = REDUCE_MAX64(v_f32_max_b(m0, m1), P8, P4, P2, P1);
        float64 s0 = 0.f, s1 = 0.f;
        for (int j = 0; j < G; j += 128) {
            int5 oc = {j, h, bt, 0, 0};
            float128 pa;
            if (j >= jA && j < tb) { pa.v1 = 0.f; pa.v2 = 0.f; }
            else {
                c[0] = j; float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores);
                float64 e0 = VSEL(EXPD(x0 - m), j, 0.f), e1 = VSEL(EXPD(x1 - m), j + 64, 0.f);
                s0 = s0 + e0; s1 = s1 + e1; pa.v1 = e0; pa.v2 = e1;
            }
            v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa));
        }
#else
        // The row's slots as three kinds of 128-blocks: [0, jF) fully valid (every lane below va: the validity select is the identity,
        // so it is left out), [jF, jA) the one partly valid block of a row with fewer than nblk blocks, [jA, tb) empty (zero-stored
        // without loads) and [tb, G) the tail block. The fully valid blocks run two per iteration with no branch in the body (the
        // first form took one block per iteration with a branch and three selects per vector and sweep: latency-bound at ~80 cycles
        // per vector on the card, level-1 profile 2026-11-16). Same operations on the same values in the same order per
        // accumulator (m0 / s0: the even 64-lane halves, m1 / s1: the odd ones), so P and the stats are bit-identical to that form
        // (-DSP_BASE).
        const int jF = va & ~127;
#if defined(GROUPS) || defined(NEAR)
        const int GE = tb + 128;                   // (the tail is less than a block, and nothing is written behind it but P = 0)
#else
#define GE G
#endif
#define SP_M1(j_)  { c[0] = (j_); float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                     m0 = v_f32_max_b(m0, x0); m1 = v_f32_max_b(m1, x1); }
#define SP_M1V(j_) { c[0] = (j_); float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                     m0 = v_f32_max_b(m0, VSEL(x0, (j_), NEG)); m1 = v_f32_max_b(m1, VSEL(x1, (j_) + 64, NEG)); }
        { int j = 0;
          for (; j + 256 <= jF; j += 256) {
              c[0] = j;       float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 64;  float64 x1 = v_f32_ld_tnsr_b(c, scores);
              c[0] = j + 128; float64 x2 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 192; float64 x3 = v_f32_ld_tnsr_b(c, scores);
              m0 = v_f32_max_b(m0, x0); m1 = v_f32_max_b(m1, x1); m0 = v_f32_max_b(m0, x2); m1 = v_f32_max_b(m1, x3);
          }
          ONCE for (; j < jF; j += 128) SP_M1(j)
#ifndef NEAR   // (a row at p >= until has more blocks than it picks: none partly valid, none empty)
          for (; j < jA; j += 128) SP_M1V(j)
#endif
          ONCE for (j = tb; j < GE; j += 128) SP_M1V(j) }
        const float64 m = REDUCE_MAX64(v_f32_max_b(m0, m1), P8, P4, P2, P1);
        float64 s0 = 0.f, s1 = 0.f;
#define SP_E1(j_)  { c[0] = (j_); float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                     float64 e0 = EXPD(x0 - m), e1 = EXPD(x1 - m); s0 = s0 + e0; s1 = s1 + e1; \
                     float128 pa; pa.v1 = e0; pa.v2 = e1; int5 oc = {(j_), h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa)); }
#define SP_E1V(j_) { c[0] = (j_); float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = (j_) + 64; float64 x1 = v_f32_ld_tnsr_b(c, scores); \
                     float64 e0 = VSEL(EXPD(x0 - m), (j_), 0.f), e1 = VSEL(EXPD(x1 - m), (j_) + 64, 0.f); s0 = s0 + e0; s1 = s1 + e1; \
                     float128 pa; pa.v1 = e0; pa.v2 = e1; int5 oc = {(j_), h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa)); }
        // a row that holds all nblk blocks (jF == tb: every row past the dense limit): its last two fully valid blocks and the tail
        // block run as ONE iteration (six exp chains side by side) instead of a 4-vector and a 2-vector one, each as long as a chain
        const int tfold = (jF == tb && jF >= 256 && tb + 128 <= G) ? 1 : 0, jL = tfold ? jF - 256 : jF;
        { int j = 0;
          for (; j + 256 <= jL; j += 256) {
              c[0] = j;       float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 64;  float64 x1 = v_f32_ld_tnsr_b(c, scores);
              c[0] = j + 128; float64 x2 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 192; float64 x3 = v_f32_ld_tnsr_b(c, scores);
              float64 e0 = EXPD(x0 - m), e1 = EXPD(x1 - m), e2 = EXPD(x2 - m), e3 = EXPD(x3 - m);
              s0 = s0 + e0; s1 = s1 + e1; s0 = s0 + e2; s1 = s1 + e3;
              float128 pa; pa.v1 = e0; pa.v2 = e1; float128 pb; pb.v1 = e2; pb.v2 = e3;
              int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa));
              oc[0] = j + 128; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pb));
          }
          if (tfold) {   // j == jF - 256: blocks j, j + 128 (fully valid) and the tail block tb, in the order of the plain loops
              c[0] = j;       float64 x0 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 64;  float64 x1 = v_f32_ld_tnsr_b(c, scores);
              c[0] = j + 128; float64 x2 = v_f32_ld_tnsr_b(c, scores); c[0] = j + 192; float64 x3 = v_f32_ld_tnsr_b(c, scores);
              c[0] = tb;      float64 x4 = v_f32_ld_tnsr_b(c, scores); c[0] = tb + 64; float64 x5 = v_f32_ld_tnsr_b(c, scores);
              float64 e0 = EXPD(x0 - m), e1 = EXPD(x1 - m), e2 = EXPD(x2 - m), e3 = EXPD(x3 - m);
              float64 e4 = VSEL(EXPD(x4 - m), tb, 0.f), e5 = VSEL(EXPD(x5 - m), tb + 64, 0.f);
              s0 = s0 + e0; s1 = s1 + e1; s0 = s0 + e2; s1 = s1 + e3; s0 = s0 + e4; s1 = s1 + e5;
              float128 pa; pa.v1 = e0; pa.v2 = e1; float128 pb; pb.v1 = e2; pb.v2 = e3; float128 pc; pc.v1 = e4; pc.v2 = e5;
              int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pa));
              oc[0] = j + 128; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pb));
              oc[0] = tb; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(pc));
              j = jF;
          }
          ONCE for (; j < jF; j += 128) SP_E1(j)
#ifndef NEAR
          for (; j < jA; j += 128) SP_E1V(j)
          { float128 zz; zz.v1 = 0.f; zz.v2 = 0.f; for (; j < tb; j += 128) { int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(zz)); } }
#endif
          ONCE for (j = tb + (tfold ? 128 : 0); j < GE; j += 128) SP_E1V(j)
#if defined(GROUPS) || defined(NEAR)
          { const bfloat128 none = 0; ONCE for (j = GE; j < PG; j += 128) { int5 oc = {j, h, bt, 0, 0}; v_bf16_st_tnsr(oc, P, none); } }
#endif
        }
#endif
        const float64 s = REDUCE64(s0 + s1, P8, P4, P2, P1);
        int5 sc = {0, 0, h, bt, 0};
        v_f32_st_tnsr(sc, stats, m); sc[1] = 1; v_f32_st_tnsr(sc, stats, s);
    }
}
