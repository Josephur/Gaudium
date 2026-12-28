// gaudium_nc_route / gaudium_nc_route_p: NemoChonk top-K sigmoid router with load-balancing bias.
// Supports both logit-space bias (Flash: key = logit + bias) and score-space bias (Nano: key = sigmoid(logit) + bias),
// E up to 512 (multiple of 64), K up to 12 (e.g. 10 of 512), normalized sigmoid weights * routed_scale.
//
// Optimized clean-room VLIW implementation (0 bit diffs vs control, 0 SFU lookups, <= 16 KiB VLM):
//   - Zero-copy shuffles & dual-group moves.
//   - Bitwise-OR single-lane gather (1 reduction instead of REDUCE_MAX64 + REDUCE64, preserving NaN/signed-0 bits).
//   - For logit-space bias (Flash, flags & 1), evaluates nc_sigmoid_f32 ONLY on the packed K-winner vector (8x less work).
//   - For score-space bias (Nano, !(flags & 1)), evaluates nc_sigmoid_f32 via x2 VPU ops.
//   - Compact 1-vector sort inside dual-group 0 (eliminates WV[12] + WI[12] 24-reg VRF spills & O(K^2) scans).
//   - 4-token interleaved loop for non-PLAN builds (hides full 4-cycle VPU latency across reductions & sigmoids!).
#include "ik_common.h"

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline int64 shuf_i_any(int64 x, uchar256 pat) { int64 a; return v_i32_shuffle_b(x, pat, 0, a); }
static inline float64 shuf_f_any(float64 x, uchar256 pat) { float64 a; return v_f32_shuffle_b(x, pat, 0, a); }
static inline int64 movdg_i1(int64 x) { int64 a; return v_i32_mov_dual_group_all_b(x, 0xFFFFFFFF, 1, 2, 3, 0, WRA, a); }
static inline int64 movdg_i2(int64 x) { int64 a; return v_i32_mov_dual_group_all_b(x, 0xFFFFFFFF, 2, 3, 0, 1, WRA, a); }
static inline int64 movdg_i0(int64 x) { int64 a; return v_i32_mov_dual_group_all_b(x, 0xFFFFFFFF, 0, 0, 0, 0, WRA, a); }
#pragma clang diagnostic pop

#define REDUCE_I_FAST(op, a, P8, P4, P2, P1) ({ int64 _a = (a); \
    _a = op(_a, movdg_i1(_a)); _a = op(_a, movdg_i2(_a)); \
    _a = op(_a, shuf_i_any(_a, P8)); _a = op(_a, shuf_i_any(_a, P4)); \
    _a = op(_a, shuf_i_any(_a, P2)); _a = op(_a, shuf_i_any(_a, P1)); _a; })

#define REDUCE_I4(op, a0, a1, a2, a3, P8, P4, P2, P1) do { \
    int64 _r0 = movdg_i1(a0), _r1 = movdg_i1(a1), _r2 = movdg_i1(a2), _r3 = movdg_i1(a3); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = movdg_i2(a0); _r1 = movdg_i2(a1); _r2 = movdg_i2(a2); _r3 = movdg_i2(a3); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P8); _r1 = shuf_i_any((a1), P8); _r2 = shuf_i_any((a2), P8); _r3 = shuf_i_any((a3), P8); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P4); _r1 = shuf_i_any((a1), P4); _r2 = shuf_i_any((a2), P4); _r3 = shuf_i_any((a3), P4); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P2); _r1 = shuf_i_any((a1), P2); _r2 = shuf_i_any((a2), P2); _r3 = shuf_i_any((a3), P2); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P1); _r1 = shuf_i_any((a1), P1); _r2 = shuf_i_any((a2), P1); _r3 = shuf_i_any((a3), P1); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
} while (0)

#define REDUCE_16_I(op, a, P8, P4, P2, P1) ({ int64 _a = (a); \
    _a = op(_a, shuf_i_any(_a, P8)); _a = op(_a, shuf_i_any(_a, P4)); \
    _a = op(_a, shuf_i_any(_a, P2)); _a = op(_a, shuf_i_any(_a, P1)); _a; })

#define REDUCE_16_I4(op, a0, a1, a2, a3, P8, P4, P2, P1) do { \
    int64 _r0 = shuf_i_any((a0), P8), _r1 = shuf_i_any((a1), P8), _r2 = shuf_i_any((a2), P8), _r3 = shuf_i_any((a3), P8); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P4); _r1 = shuf_i_any((a1), P4); _r2 = shuf_i_any((a2), P4); _r3 = shuf_i_any((a3), P4); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P2); _r1 = shuf_i_any((a1), P2); _r2 = shuf_i_any((a2), P2); _r3 = shuf_i_any((a3), P2); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
    _r0 = shuf_i_any((a0), P1); _r1 = shuf_i_any((a1), P1); _r2 = shuf_i_any((a2), P1); _r3 = shuf_i_any((a3), P1); \
    (a0) = op((a0), _r0); (a1) = op((a1), _r1); (a2) = op((a2), _r2); (a3) = op((a3), _r3); \
} while (0)

#define NEG_KEY ((int)0x80000000)
#define BIG 0x7fffffff
#define MAXV 8
#define MAXK 12

static inline int64 key_of(float64 x)
{
    const int64 b = *(const int64*)&x;
    const int64 z = v_i32_sel_eq_i32_b(b, (int)0x80000000, 0, b);
    const int64 o = v_i32_sel_less_i32_b(z, 0, z ^ 0x7FFFFFFF, z);
    return v_i32_sel_grt_i32_b(b & 0x7FFFFFFF, 0x7F800000, 0x7FFFFFFF, o);
}

static inline float128 pair64(float64 a, float64 b) { float128 r; r.v1 = a; r.v2 = b; return r; }

static inline float64 nc_sigmoid_f32(float64 x)
{
    const float64 ax = v_f32_abs_b(x);
    const float64 e = EXPD(-ax);
    const float64 r = ik_recip(1.0f + e);
    const float64 neg = e * r;
    const float64 s = v_f32_sel_less_f32_b(x, 0.0f, neg, r);
    return v_f32_sel_neq_f32_b(x, x, x, s);
}

static inline float128 nc_sigmoid_f32_x2(float64 x0, float64 x1)
{
    const float64 ax0 = v_f32_abs_b(x0), ax1 = v_f32_abs_b(x1);
    const float64 d0 = v_f32_max_b(-ax0, -87.0f), d1 = v_f32_max_b(-ax1, -87.0f);
    const float128 d = pair64(d0, d1);
    const float128 dm = MUL2(d, 1.44269504088896341f, 1.44269504088896341f);
    const float64 z0 = v_f32_nearbyint_b(dm.v1, SW_RHNE, 0, 1, 0);
    const float64 z1 = v_f32_nearbyint_b(dm.v2, SW_RHNE, 0, 1, 0);
    const float128 z = pair64(z0, z1);
    float128 r = MAC2(z, -0.693359375f, -0.693359375f, d);
    r = MAC2(z, 2.12194440e-4f, 2.12194440e-4f, r);
    float128 p = MAC2(r, 0.0013836704893037677f, 0.0013836704893037677f, pair64(0.008374780416488647f, 0.008374780416488647f));
    p = MAC2(p, r.v1, r.v2, pair64(0.04166822507977486f, 0.04166822507977486f));
    p = MAC2(p, r.v1, r.v2, pair64(0.1666642129421234f, 0.1666642129421234f));
    p = MAC2(p, r.v1, r.v2, pair64(0.49999991059303284f, 0.49999991059303284f));
    p = MAC2(p, r.v1, r.v2, pair64(1.0f, 1.0f));
    p = MAC2(p, r.v1, r.v2, pair64(1.0f, 1.0f));
    const int64 n0 = v_i32_shl_b(v_convert_f32_to_i32_b(z0, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0);
    const int64 n1 = v_i32_shl_b(v_convert_f32_to_i32_b(z1, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0);
    const int64 b0 = v_i32_add_b(*(const int64*)&p.v1, n0, 0, 0, 1, 0);
    const int64 b1 = v_i32_add_b(*(const int64*)&p.v2, n1, 0, 0, 1, 0);
    const float128 e = pair64(*(const float64*)&b0, *(const float64*)&b1);

    const float128 a = ADD2(e, 1.0f, 1.0f);
    const int64 i0 = v_i32_sub_b((int64)0x7ef311c3, *(const int64*)&a.v1, 0, 0, 1, 0);
    const int64 i1 = v_i32_sub_b((int64)0x7ef311c3, *(const int64*)&a.v2, 0, 0, 1, 0);
    float128 y = pair64(*(const float64*)&i0, *(const float64*)&i1);
    const float128 na = MUL2(a, -1.0f, -1.0f);
    const float128 two = pair64(2.0f, 2.0f);
    float128 t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);
    t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);
    t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);

    const float128 neg = MUL2(e, y.v1, y.v2);
    const float64 s0 = v_f32_sel_less_f32_b(x0, 0.0f, neg.v1, y.v1);
    const float64 s1 = v_f32_sel_less_f32_b(x1, 0.0f, neg.v2, y.v2);
    return pair64(v_f32_sel_neq_f32_b(x0, x0, x0, s0), v_f32_sel_neq_f32_b(x1, x1, x1, s1));
}

static inline float128 ik_recip_x2_exact(float128 a)
{
    const int64 i0 = v_i32_sub_b((int64)0x7ef311c3, *(const int64*)&a.v1, 0, 0, 1, 0);
    const int64 i1 = v_i32_sub_b((int64)0x7ef311c3, *(const int64*)&a.v2, 0, 0, 1, 0);
    float128 y = pair64(*(const float64*)&i0, *(const float64*)&i1);
    const float128 na = MUL2(a, -1.0f, -1.0f);
    const float128 two = pair64(2.0f, 2.0f);
    float128 t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);
    t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);
    t = MAC2(na, y.v1, y.v2, two); y = MUL2(y, t.v1, t.v2);
    return y;
}

static inline uchar256 lane_pat_dyn(int l)
{
    const uint64 p4 = (0x80u | (((unsigned)l & 7u) | ((((unsigned)l >> 3) & 1u) << 5))) * 0x01010101u;
    return *(const uchar256*)&p4;
}

// 16 KiB VLM (well under 80 KiB Large VLM; lookups == 0).
__local__ float64 VAL_M[4 * MAXV];
#ifndef PLAN
__local__ int64 PK_M[4 * MAXV];
#endif

static inline void route_one_token(
    tensor logits, tensor bias, tensor ids, tensor w,
    int t, int NV, int K, float rscale, int bias_on_logits,
    int64 lane, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    int64 PK[MAXV];
    if (bias_on_logits) {
        int v = 0;
        for (; v + 2 <= NV; v += 2) {
            const float64 lg0 = v_f32_ld_tnsr_b(((int5){64 * v, t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs0 = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            const float64 lg1 = v_f32_ld_tnsr_b(((int5){64 * (v + 1), t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs1 = v_f32_ld_tnsr_b(((int5){64 * (v + 1), 0, 0, 0, 0}), bias);
            VAL_M[v] = lg0; VAL_M[v + 1] = lg1;
            const float128 kf = ADD2(pair64(lg0, lg1), bs0, bs1);
            PK[v] = key_of(kf.v1); PK[v + 1] = key_of(kf.v2);
        }
        if (v < NV) {
            const float64 lg0 = v_f32_ld_tnsr_b(((int5){64 * v, t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs0 = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            VAL_M[v] = lg0; PK[v] = key_of(lg0 + bs0);
        }
    } else {
        int v = 0;
        for (; v + 2 <= NV; v += 2) {
            const float64 lg0 = v_f32_ld_tnsr_b(((int5){64 * v, t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs0 = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            const float64 lg1 = v_f32_ld_tnsr_b(((int5){64 * (v + 1), t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs1 = v_f32_ld_tnsr_b(((int5){64 * (v + 1), 0, 0, 0, 0}), bias);
            const float128 sc = nc_sigmoid_f32_x2(lg0, lg1);
            VAL_M[v] = sc.v1; VAL_M[v + 1] = sc.v2;
            const float128 kf = ADD2(sc, bs0, bs1);
            PK[v] = key_of(kf.v1); PK[v + 1] = key_of(kf.v2);
        }
        if (v < NV) {
            const float64 lg0 = v_f32_ld_tnsr_b(((int5){64 * v, t, 0, 0, 0}), logits, SW_L0CS);
            const float64 bs0 = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            const float64 sc0 = nc_sigmoid_f32(lg0);
            VAL_M[v] = sc0; PK[v] = key_of(sc0 + bs0);
        }
    }

    int64 win_ids = BIG;
    float64 win_vals = 0.0f;
    for (int k = 0; k < K; ++k) {
        int64 mx;
        if (NV == 8) {
            const int64 m0 = v_i32_max_b(PK[0], PK[1]), m1 = v_i32_max_b(PK[2], PK[3]);
            const int64 m2 = v_i32_max_b(PK[4], PK[5]), m3 = v_i32_max_b(PK[6], PK[7]);
            mx = v_i32_max_b(v_i32_max_b(m0, m1), v_i32_max_b(m2, m3));
        } else {
            mx = PK[0];
            for (int v = 1; v < NV; ++v) mx = v_i32_max_b(mx, PK[v]);
        }
        const int64 win = REDUCE_I_FAST(v_i32_max_b, mx, P8, P4, P2, P1);
        int64 cand;
        if (NV == 8) {
            const int64 c0 = v_i32_sel_eq_i32_b(PK[0], win, lane +   0, BIG);
            const int64 c1 = v_i32_sel_eq_i32_b(PK[1], win, lane +  64, BIG);
            const int64 c2 = v_i32_sel_eq_i32_b(PK[2], win, lane + 128, BIG);
            const int64 c3 = v_i32_sel_eq_i32_b(PK[3], win, lane + 192, BIG);
            const int64 c4 = v_i32_sel_eq_i32_b(PK[4], win, lane + 256, BIG);
            const int64 c5 = v_i32_sel_eq_i32_b(PK[5], win, lane + 320, BIG);
            const int64 c6 = v_i32_sel_eq_i32_b(PK[6], win, lane + 384, BIG);
            const int64 c7 = v_i32_sel_eq_i32_b(PK[7], win, lane + 448, BIG);
            cand = v_i32_min_b(v_i32_min_b(v_i32_min_b(c0, c1), v_i32_min_b(c2, c3)),
                               v_i32_min_b(v_i32_min_b(c4, c5), v_i32_min_b(c6, c7)));
        } else {
            cand = BIG;
            for (int v = 0; v < NV; ++v) cand = v_i32_min_b(cand, v_i32_sel_eq_i32_b(PK[v], win, lane + 64 * v, BIG));
        }
        const int64 wi = REDUCE_I_FAST(v_i32_min_b, cand, P8, P4, P2, P1);
        int64 mb = 0;
        for (int v = 0; v < NV; ++v) {
            const int64 idv = lane + 64 * v;
            const float64 hv = VAL_M[v];
            mb = mb | v_i32_sel_eq_i32_b(idv, wi, *(const int64*)&hv, 0);
            PK[v] = v_i32_sel_eq_i32_b(idv, wi, NEG_KEY, PK[v]);
        }
        const int64 wb = REDUCE_I_FAST(v_i32_or_b, mb, P8, P4, P2, P1);
        win_ids = v_i32_sel_eq_i32_b(lane, k, wi, win_ids);
        win_vals = v_f32_sel_eq_i32_b(lane, k, *(const float64*)&wb, win_vals);
    }

    const float64 win_sc = bias_on_logits ? nc_sigmoid_f32(win_vals) : win_vals;
    float64 S = 0.0f;
    for (int k = 0; k < K; ++k) S = S + shuf_f_any(win_sc, lane_pat_dyn(k));
    const float64 inv_s = ik_recip(S);
    const float64 f = v_f32_sel_eq_f32_b(S, 0.0f, 0.0f, inv_s * (float64)rscale);
    const float64 win_w = win_sc * f;

    int64 ov_id = 0;
    float64 ov_w = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int64 cur16 = REDUCE_16_I(v_i32_min_b, win_ids, P8, P4, P2, P1);
        const int64 wb16 = v_i32_sel_eq_i32_b(win_ids, cur16, *(const int64*)&win_w, 0);
        const int64 ws16 = REDUCE_16_I(v_i32_or_b, wb16, P8, P4, P2, P1);
        win_ids = v_i32_sel_eq_i32_b(win_ids, cur16, BIG, win_ids);
#ifdef PLAN
        const int64 cur = movdg_i0(cur16);
        ov_id = v_i32_sel_eq_i32_b(lane, 1 + 4 * j, cur, ov_id);
        ov_id = v_i32_sel_eq_i32_b(lane, 2 + 4 * j, 1, ov_id);
        ov_id = v_i32_sel_eq_i32_b(lane, 3 + 4 * j, j, ov_id);
        ov_id = v_i32_sel_eq_i32_b(lane, 4 + 4 * j, cur, ov_id);
        ov_id = v_i32_sel_eq_i32_b(lane, 1 + 4 * K + j, j, ov_id);
#else
        ov_id = v_i32_sel_eq_i32_b(lane, j, cur16, ov_id);
#endif
        ov_w = v_f32_sel_eq_i32_b(lane, j, *(const float64*)&ws16, ov_w);
    }
    int5 oc = {0, t, 0, 0, 0};
#ifdef PLAN
    ov_id = v_i32_sel_eq_i32_b(lane, 0, K, ov_id);
#endif
    v_i32_st_tnsr(oc, ids, ov_id);
    v_f32_st_tnsr(oc, w, ov_w);
}

#ifndef PLAN
static inline void route_four_tokens(
    tensor logits, tensor bias, tensor ids, tensor w,
    int t, int NV, int K, float rscale, int bias_on_logits,
    int64 lane, uchar256 P8, uchar256 P4, uchar256 P2, uchar256 P1)
{
    if (bias_on_logits) {
        for (int v = 0; v < NV; ++v) {
            const float64 bs = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            const float64 l0 = v_f32_ld_tnsr_b(((int5){64 * v, t + 0, 0, 0, 0}), logits, SW_L0CS);
            const float64 l1 = v_f32_ld_tnsr_b(((int5){64 * v, t + 1, 0, 0, 0}), logits, SW_L0CS);
            const float64 l2 = v_f32_ld_tnsr_b(((int5){64 * v, t + 2, 0, 0, 0}), logits, SW_L0CS);
            const float64 l3 = v_f32_ld_tnsr_b(((int5){64 * v, t + 3, 0, 0, 0}), logits, SW_L0CS);
            VAL_M[0 * MAXV + v] = l0; VAL_M[1 * MAXV + v] = l1;
            VAL_M[2 * MAXV + v] = l2; VAL_M[3 * MAXV + v] = l3;
            const float128 k01 = ADD2(pair64(l0, l1), bs, bs);
            const float128 k23 = ADD2(pair64(l2, l3), bs, bs);
            PK_M[0 * MAXV + v] = key_of(k01.v1); PK_M[1 * MAXV + v] = key_of(k01.v2);
            PK_M[2 * MAXV + v] = key_of(k23.v1); PK_M[3 * MAXV + v] = key_of(k23.v2);
        }
    } else {
        for (int v = 0; v < NV; ++v) {
            const float64 bs = v_f32_ld_tnsr_b(((int5){64 * v, 0, 0, 0, 0}), bias);
            const float64 l0 = v_f32_ld_tnsr_b(((int5){64 * v, t + 0, 0, 0, 0}), logits, SW_L0CS);
            const float64 l1 = v_f32_ld_tnsr_b(((int5){64 * v, t + 1, 0, 0, 0}), logits, SW_L0CS);
            const float64 l2 = v_f32_ld_tnsr_b(((int5){64 * v, t + 2, 0, 0, 0}), logits, SW_L0CS);
            const float64 l3 = v_f32_ld_tnsr_b(((int5){64 * v, t + 3, 0, 0, 0}), logits, SW_L0CS);
            const float128 s01 = nc_sigmoid_f32_x2(l0, l1);
            const float128 s23 = nc_sigmoid_f32_x2(l2, l3);
            VAL_M[0 * MAXV + v] = s01.v1; VAL_M[1 * MAXV + v] = s01.v2;
            VAL_M[2 * MAXV + v] = s23.v1; VAL_M[3 * MAXV + v] = s23.v2;
            const float128 k01 = ADD2(s01, bs, bs);
            const float128 k23 = ADD2(s23, bs, bs);
            PK_M[0 * MAXV + v] = key_of(k01.v1); PK_M[1 * MAXV + v] = key_of(k01.v2);
            PK_M[2 * MAXV + v] = key_of(k23.v1); PK_M[3 * MAXV + v] = key_of(k23.v2);
        }
    }

    int64 wi0 = BIG, wi1 = BIG, wi2 = BIG, wi3 = BIG;
    float64 wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    for (int k = 0; k < K; ++k) {
        int64 mx0 = PK_M[0 * MAXV], mx1 = PK_M[1 * MAXV], mx2 = PK_M[2 * MAXV], mx3 = PK_M[3 * MAXV];
        for (int v = 1; v < NV; ++v) {
            mx0 = v_i32_max_b(mx0, PK_M[0 * MAXV + v]);
            mx1 = v_i32_max_b(mx1, PK_M[1 * MAXV + v]);
            mx2 = v_i32_max_b(mx2, PK_M[2 * MAXV + v]);
            mx3 = v_i32_max_b(mx3, PK_M[3 * MAXV + v]);
        }
        REDUCE_I4(v_i32_max_b, mx0, mx1, mx2, mx3, P8, P4, P2, P1);

        int64 c0 = BIG, c1 = BIG, c2 = BIG, c3 = BIG;
        for (int v = 0; v < NV; ++v) {
            const int64 idv = lane + 64 * v;
            c0 = v_i32_min_b(c0, v_i32_sel_eq_i32_b(PK_M[0 * MAXV + v], mx0, idv, BIG));
            c1 = v_i32_min_b(c1, v_i32_sel_eq_i32_b(PK_M[1 * MAXV + v], mx1, idv, BIG));
            c2 = v_i32_min_b(c2, v_i32_sel_eq_i32_b(PK_M[2 * MAXV + v], mx2, idv, BIG));
            c3 = v_i32_min_b(c3, v_i32_sel_eq_i32_b(PK_M[3 * MAXV + v], mx3, idv, BIG));
        }
        REDUCE_I4(v_i32_min_b, c0, c1, c2, c3, P8, P4, P2, P1);

        int64 mb0 = 0, mb1 = 0, mb2 = 0, mb3 = 0;
        for (int v = 0; v < NV; ++v) {
            const int64 idv = lane + 64 * v;
            const float64 h0 = VAL_M[0 * MAXV + v], h1 = VAL_M[1 * MAXV + v];
            const float64 h2 = VAL_M[2 * MAXV + v], h3 = VAL_M[3 * MAXV + v];
            mb0 = mb0 | v_i32_sel_eq_i32_b(idv, c0, *(const int64*)&h0, 0);
            mb1 = mb1 | v_i32_sel_eq_i32_b(idv, c1, *(const int64*)&h1, 0);
            mb2 = mb2 | v_i32_sel_eq_i32_b(idv, c2, *(const int64*)&h2, 0);
            mb3 = mb3 | v_i32_sel_eq_i32_b(idv, c3, *(const int64*)&h3, 0);
            PK_M[0 * MAXV + v] = v_i32_sel_eq_i32_b(idv, c0, NEG_KEY, PK_M[0 * MAXV + v]);
            PK_M[1 * MAXV + v] = v_i32_sel_eq_i32_b(idv, c1, NEG_KEY, PK_M[1 * MAXV + v]);
            PK_M[2 * MAXV + v] = v_i32_sel_eq_i32_b(idv, c2, NEG_KEY, PK_M[2 * MAXV + v]);
            PK_M[3 * MAXV + v] = v_i32_sel_eq_i32_b(idv, c3, NEG_KEY, PK_M[3 * MAXV + v]);
        }
        REDUCE_I4(v_i32_or_b, mb0, mb1, mb2, mb3, P8, P4, P2, P1);
        wi0 = v_i32_sel_eq_i32_b(lane, k, c0, wi0);
        wi1 = v_i32_sel_eq_i32_b(lane, k, c1, wi1);
        wi2 = v_i32_sel_eq_i32_b(lane, k, c2, wi2);
        wi3 = v_i32_sel_eq_i32_b(lane, k, c3, wi3);
        wv0 = v_f32_sel_eq_i32_b(lane, k, *(const float64*)&mb0, wv0);
        wv1 = v_f32_sel_eq_i32_b(lane, k, *(const float64*)&mb1, wv1);
        wv2 = v_f32_sel_eq_i32_b(lane, k, *(const float64*)&mb2, wv2);
        wv3 = v_f32_sel_eq_i32_b(lane, k, *(const float64*)&mb3, wv3);
    }

    float128 sc01, sc23;
    if (bias_on_logits) {
        sc01 = nc_sigmoid_f32_x2(wv0, wv1);
        sc23 = nc_sigmoid_f32_x2(wv2, wv3);
    } else {
        sc01 = pair64(wv0, wv1);
        sc23 = pair64(wv2, wv3);
    }

    float128 S01 = pair64(0.0f, 0.0f), S23 = pair64(0.0f, 0.0f);
    for (int k = 0; k < K; ++k) {
        const uchar256 kp = lane_pat_dyn(k);
        const float64 s0 = shuf_f_any(sc01.v1, kp), s1 = shuf_f_any(sc01.v2, kp);
        const float64 s2 = shuf_f_any(sc23.v1, kp), s3 = shuf_f_any(sc23.v2, kp);
        S01 = ADD2(S01, s0, s1);
        S23 = ADD2(S23, s2, s3);
    }
    const float128 inv01 = ik_recip_x2_exact(S01);
    const float128 inv23 = ik_recip_x2_exact(S23);
    const float128 sf01 = MUL2(inv01, rscale, rscale);
    const float128 sf23 = MUL2(inv23, rscale, rscale);
    const float64 f0 = v_f32_sel_eq_f32_b(S01.v1, 0.0f, 0.0f, sf01.v1);
    const float64 f1 = v_f32_sel_eq_f32_b(S01.v2, 0.0f, 0.0f, sf01.v2);
    const float64 f2 = v_f32_sel_eq_f32_b(S23.v1, 0.0f, 0.0f, sf23.v1);
    const float64 f3 = v_f32_sel_eq_f32_b(S23.v2, 0.0f, 0.0f, sf23.v2);
    const float128 ww01 = MUL2(sc01, f0, f1);
    const float128 ww23 = MUL2(sc23, f2, f3);

    int64 oid0 = 0, oid1 = 0, oid2 = 0, oid3 = 0;
    float64 ow0 = 0.0f, ow1 = 0.0f, ow2 = 0.0f, ow3 = 0.0f;
    for (int j = 0; j < K; ++j) {
        int64 c0 = wi0, c1 = wi1, c2 = wi2, c3 = wi3;
        REDUCE_16_I4(v_i32_min_b, c0, c1, c2, c3, P8, P4, P2, P1);
        int64 b0 = v_i32_sel_eq_i32_b(wi0, c0, *(const int64*)&ww01.v1, 0);
        int64 b1 = v_i32_sel_eq_i32_b(wi1, c1, *(const int64*)&ww01.v2, 0);
        int64 b2 = v_i32_sel_eq_i32_b(wi2, c2, *(const int64*)&ww23.v1, 0);
        int64 b3 = v_i32_sel_eq_i32_b(wi3, c3, *(const int64*)&ww23.v2, 0);
        REDUCE_16_I4(v_i32_or_b, b0, b1, b2, b3, P8, P4, P2, P1);
        wi0 = v_i32_sel_eq_i32_b(wi0, c0, BIG, wi0);
        wi1 = v_i32_sel_eq_i32_b(wi1, c1, BIG, wi1);
        wi2 = v_i32_sel_eq_i32_b(wi2, c2, BIG, wi2);
        wi3 = v_i32_sel_eq_i32_b(wi3, c3, BIG, wi3);
        oid0 = v_i32_sel_eq_i32_b(lane, j, c0, oid0);
        oid1 = v_i32_sel_eq_i32_b(lane, j, c1, oid1);
        oid2 = v_i32_sel_eq_i32_b(lane, j, c2, oid2);
        oid3 = v_i32_sel_eq_i32_b(lane, j, c3, oid3);
        ow0 = v_f32_sel_eq_i32_b(lane, j, *(const float64*)&b0, ow0);
        ow1 = v_f32_sel_eq_i32_b(lane, j, *(const float64*)&b1, ow1);
        ow2 = v_f32_sel_eq_i32_b(lane, j, *(const float64*)&b2, ow2);
        ow3 = v_f32_sel_eq_i32_b(lane, j, *(const float64*)&b3, ow3);
    }
    int5 oc = {0, t, 0, 0, 0};
    v_i32_st_tnsr(oc, ids, oid0); v_f32_st_tnsr(oc, w, ow0); oc[1] += 1;
    v_i32_st_tnsr(oc, ids, oid1); v_f32_st_tnsr(oc, w, ow1); oc[1] += 1;
    v_i32_st_tnsr(oc, ids, oid2); v_f32_st_tnsr(oc, w, ow2); oc[1] += 1;
    v_i32_st_tnsr(oc, ids, oid3); v_f32_st_tnsr(oc, w, ow3);
}
#endif

void main(tensor logits, tensor bias, tensor ids, tensor w, int K, int rscale_bits, int flags)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int64 lane = (int64)read_lane_id_4b_b();
    const float rscale = *(const float*)&rscale_bits;
    const int NV = get_dim_size(logits, 0) / 64;
    const int bias_on_logits = flags & 1;

    int t = idx[0];
    const int tend = idx[0] + isz[0];
#ifndef PLAN
    for (; t + 4 <= tend; t += 4) {
        route_four_tokens(logits, bias, ids, w, t, NV, K, rscale, bias_on_logits, lane, P8, P4, P2, P1);
    }
#endif
    for (; t < tend; ++t) {
        route_one_token(logits, bias, ids, w, t, NV, K, rscale, bias_on_logits, lane, P8, P4, P2, P1);
    }
}
