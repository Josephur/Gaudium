// gdn_one: a gated DeltaNet layer between its products, for a step of one row, in one launch. It is gdn_prepg, gdn_gate, gdn_grid and gdn_postd of
// one row behind each other, with the same operations on every element, so it leaves their bits. What they hand on stays in registers and local memory.
//
// Why a kernel of its own: a core keeps one table of special functions, and one that uses any has 16 KB of local memory. Here every sigmoid comes
// first, then the logarithm, then the reciprocal roots, which the output norm needs again. The chunk's k by columns goes past once, with the state.
//
//  0 qkvz {.., 1} BF16: q, k, v of every channel     1 conv_w {QKV, 4}   2 cs {QKV, 3, ring}   3 slot {1}: the row of the ring to go on behind
//  4 ba {128, 1} BF16   5 A_log {64}   6 dt_bias {64}   7 z BF16: its last 128 HV channels are the output's gate   8 norm_w {128}
//  9 cursor {1}: the position of the row     (-DFP8_OUT: 10 scale {1})
//  -DSCALED: behind it the BF16 scale {Z} of every channel of qkvz, a raw FP8 product that also holds the gate. Each load of it is
//  then the one BF16 multiplication of direct_chscale.
//  then kept {QKV, 3}: the conv state behind the row, S, KP and P as in gdn_grid, core {128 HV, 1} BF16 or FP8.
//  -DGDN_SIDES: one program for every step, as gdn_prepgs. There is no operand 2, and kept {QKV, 3, 2R} has two sides of R rows. The slot names the
//  row to go on behind, 0..2R-1, and the row behind this one goes to the other side's row 0. The caller checks the slot before every launch.
// No bias. Index space {HV / 2}: a point is two neighbouring value heads, one FP8 vector of the output.
// With three value heads per key head a point may meet two key heads, and two points one. The one with its first value head stores what
// belongs to the key head. The others load KP, which it may just be storing: only the lane of this row changes, and that lane they take from their own k.
#include "gdn_shape.h"
#include "gdn_grid.h"
#include "gdn_ops.h"

#ifdef GATE_SIGMOID
#define GATE(z) v_sigmoid_f32(z)
#else
#define GATE(z) ((z) * v_sigmoid_f32(z))
#endif

__local__ float64 PATS[16];                // pat_of(0..15)
__local__ float64 QK[8];                   // [4 i]: q, k of key head i of the point, two vectors each
__local__ float64 VZ[8];                   // [4 h]: v, then the gate of value head h of the point
#define PAT(e) ((uchar256)PATS[e])
#define GROUPS _Pragma("nounroll") for (int g = 0; g < 4; ++g)
#define G0_OF(to, x) { const float64 y_ = (x); to = DG(y_, 0); (x) = v_f32_mov_dual_group_all_b(y_, 0xFFFFFFFF, 1, 2, 3, 0, WRA, y_); }
#define EACH_HEAD(h) _Pragma("unroll") for (int h = 0; h < 2; ++h)

#ifdef GDN_SIDES
#define INTO into
#else
#define INTO 0   // (a literal: the compiler packs these stores better)
#endif
// The convolution of block j (128 channels) and its SiLU. The conv state behind the row goes to `kept`, row `into`, where `keeps`.
#ifdef SCALED
#define CHS tensor chs,
#define CHS_ARG chs,
#define LDQ(c_, from) v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c_, 0, 0, 0, 0}, from), v_bf16_ld_tnsr_b((int5){c_, 0, 0, 0, 0}, chs))
#else
#define CHS
#define CHS_ARG
#define LDQ(c_, from) v_bf16_ld_tnsr_b((int5){c_, 0, 0, 0, 0}, from)
#endif
static inline float128 conv(tensor qkvz, CHS tensor conv_w, tensor cs, tensor kept, int slot, int into, int j, bool keeps) {
    const int a = 128 * j, b = a + 64;
#define LD2(t, r, p) pair(v_f32_ld_tnsr_b((int5){a, r, p, 0, 0}, t), v_f32_ld_tnsr_b((int5){b, r, p, 0, 0}, t))
    const float128 w3 = LD2(conv_w, 3, 0), w2 = LD2(conv_w, 2, 0), w1 = LD2(conv_w, 1, 0), w0 = LD2(conv_w, 0, 0);
    const float128 x3 = LD2(cs, 0, slot), x2 = LD2(cs, 1, slot), x1 = LD2(cs, 2, slot);
    const float128 x = v_convert_bf16_to_f32_all_b(LDQ(a, qkvz));
    float128 y;
    y.v1 = v_f32_mac_b(w3.v1, x.v1, 0.f); y.v2 = v_f32_mac_b(w3.v2, x.v2, 0.f);
    y.v1 = v_f32_mac_b(w2.v1, x1.v1, y.v1); y.v2 = v_f32_mac_b(w2.v2, x1.v2, y.v2);
    y.v1 = v_f32_mac_b(w1.v1, x2.v1, y.v1); y.v2 = v_f32_mac_b(w1.v2, x2.v2, y.v2);
    y.v1 = v_f32_mac_b(w0.v1, x3.v1, y.v1); y.v2 = v_f32_mac_b(w0.v2, x3.v2, y.v2);
#define ST2(t, r, x) v_f32_st_tnsr((int5){a, r, INTO, 0, 0}, t, (x).v1, 0, keeps); v_f32_st_tnsr((int5){b, r, INTO, 0, 0}, t, (x).v2, 0, keeps);
    ST2(kept, 0, x2) ST2(kept, 1, x1) ST2(kept, 2, x)
    y.v1 = silu(y.v1); y.v2 = silu(y.v2);
    return y;
}

// The state behind the chunk's last row into slot `into`, as next_state of gdn_grid leaves it: that row's k and d are `k` and `d63`, `e63` its stored E.
// Eight rows c of S at a time. KP has k[u][c] of all rows u in one vector: with E it gives the factors of one c, a lane per row. (The columns in KP
// lack the last row, which only this launch has: it comes from `k`.)
static inline void next_state(tensor S, tensor KP, tensor P, int h, int par, int into, float64 e63, const __local__ float64* k, float128 d63) {
    const float64 G = lane_of(e63, CHUNK - 1), e = v_f32_sel_eq_i32_b((int64)V_LANE_ID_32, CHUNK - 1, 1.f, e63);
    const bool64 last = v_i32_cmp_eq_b((int64)V_LANE_ID_32, CHUNK - 1);
    const int kh = h / GDN_REP;
#define EIGHT(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define FACTOR(j) float128 r##j = {0}; float64 w##j = v_f32_mov_vb(ELEM(kg, PAT(8 * (i & 1) + j)), 0, v_f32_ld_tnsr_b((int5){0, c0 + j, kh, par, 0}, KP), last); \
        w##j = grid_product(w##j, e);
#define GROUP(j) float64 f##j; G0_OF(f##j, w##j)
#define ADD(j) { const float64 x = ELEM(f##j, pat); r##j = MAC2(d, x, x, r##j); }
#define PUT(j) { const int c = c0 + j; const int5 f0 = {0, c, h, par, 0}, f1 = {64, c, h, par, 0}, t0 = {0, c, h, into, 0}, t1 = {64, c, h, into, 0}; \
        v_f32_st_tnsr(t0, S, on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(f0, S), r##j.v1))); v_f32_st_tnsr(t1, S, on_grid(v_f32_mac_b(G, v_f32_ld_tnsr_b(f1, S), r##j.v2))); }
    int5 d0 = {0, 0, h, par, 0}, d1 = d0;
#pragma nounroll
    for (int pass = 0; pass < 16; ++pass) {
        const int i = pass & 7, c0 = 8 * pass, g_ = i >> 1;
        float64 kg = k[pass >> 3];
        if (g_ < 2) { if (g_ == 0) kg = DG(kg, 0); else kg = DG(kg, 1); } else { if (g_ == 2) kg = DG(kg, 2); else kg = DG(kg, 3); }
        EIGHT(FACTOR)
        GROUPS {
            EIGHT(GROUP)
#pragma nounroll
            for (int u = 16 * g; u < 16 * g + 16; ++u) {
                const bool old = u < CHUNK - 1;
                d0[1] = 2 * u; d1[1] = 2 * u + 1;
                const uchar256 pat = PAT(u & 15);
                const float128 d = pair(v_f32_ld_tnsr_b(d0, P, 0, d63.v1, old), v_f32_ld_tnsr_b(d1, P, 0, d63.v2, old));
                EIGHT(ADD)
            }
        }
        EIGHT(PUT)
    }
}

struct Out { float128 of[2]; };
// The row for the two value heads of a point: gdn_grid with T = 1, the sums over the state, the chunk's k and the chunk's d. A head takes its own k and
// q where the two may belong to different key heads. The slowest core has two of them then, so the others lose nothing by it.
#define KEYS (GDN_REP % 2 ? 2 : 1)
#define EACH_KEY(i) _Pragma("unroll") for (int i = 0; i < KEYS; ++i)
#define KEY(h) (KEYS == 1 ? 0 : (h))
static inline Out row(tensor S, tensor KP, tensor P, int h0, int t, int par, int next, float64 eg, float64 beta) {
    Out o;
    const bool64 mine = v_i32_cmp_eq_b((int64)V_LANE_ID_32, t);
    int kh[KEYS]; bool keeps[KEYS];
    float128 cr[KEYS], a[2], b[2];
    EACH_KEY(i) { kh[i] = (h0 + i) / GDN_REP; keeps[i] = h0 + i == kh[i] * GDN_REP; cr[i] = (float128){0}; }
    EACH_HEAD(h) { a[h] = (float128){0}; b[h] = (float128){0}; }
#pragma nounroll
    for (int hf = 0; hf < 2; ++hf) {
        float64 q[KEYS], k[KEYS];
        EACH_KEY(i) { q[i] = QK[4 * i + hf]; k[i] = QK[4 * i + 2 + hf]; v_f32_st_tnsr((int5){0, 128 + 2 * t + hf, kh[i], par, 0}, KP, k[i], 0, keeps[i]); }
        // (a coordinate for every stream of loads: a loop that builds them anew waits for them, not for the vectors)
        int5 kc[KEYS], s0[2], s1[2];
        EACH_KEY(i) kc[i] = (int5){0, 0, kh[i], par, 0};
        EACH_HEAD(h) { s0[h] = (int5){0, 0, h0 + h, par, 0}; s1[h] = (int5){64, 0, h0 + h, par, 0}; }
        GROUPS {
            float64 qg[KEYS], kg[KEYS];
            EACH_KEY(i) { G0_OF(qg[i], q[i]) G0_OF(kg[i], k[i]) }
            _Pragma("unroll 4") for (int e = 0; e < 16; ++e) {
                const uchar256 pat = PAT(e); const int c = 64 * hf + 16 * g + e;
                float64 qb[KEYS], kb[KEYS];
                EACH_KEY(i) {
                    qb[i] = ELEM(qg[i], pat); kb[i] = ELEM(kg[i], pat);
                    kc[i][1] = c;
                    const float64 col = v_f32_mov_vb(kb[i], 0, v_f32_ld_tnsr_b(kc[i], KP), mine);
                    v_f32_st_tnsr(kc[i], KP, col, 0, keeps[i]);
                    cr[i] = MAC2(pair(col, col), kb[i], qb[i], cr[i]);
                }
                EACH_HEAD(h) {
                    s0[h][1] = c; s1[h][1] = c;
                    const float128 s = pair(v_f32_ld_tnsr_b(s0[h], S), v_f32_ld_tnsr_b(s1[h], S));
                    a[h] = MAC2(s, kb[KEY(h)], kb[KEY(h)], a[h]); b[h] = MAC2(s, qb[KEY(h)], qb[KEY(h)], b[h]);
                }
            }
        }
    }
    float64 G[2], keep[2], wr[2];
    float128 x[2], y[2];
    {
        float64 ct[2], rt[2];
        EACH_HEAD(h) {
            float64 before = e_first();
            if (t > 0) before = v_f32_ld_tnsr_b((int5){0, 127 + t, h0 + h, par, 0}, P);
            const float64 now = before * lane_of(eg, h0 + h), e = e_coef(now, t);
            G[h] = lane_of(now, CHUNK - 1); keep[h] = e_keep(now, e, t);
            const float128 w = grid_products(cr[KEY(h)], e);
            ct[h] = w.v1; rt[h] = w.v2; wr[h] = w.v2;
            v_f32_st_tnsr((int5){0, 128 + t, h0 + h, par, 0}, P, keep[h]);
            x[h] = (float128){0}; y[h] = (float128){0};
        }
        int5 d0[2], d1[2];
        EACH_HEAD(h) { d0[h] = (int5){0, 0, h0 + h, par, 0}; d1[h] = d0[h]; }
        GROUPS {
            float64 cg[2], rg[2];
            EACH_HEAD(h) { G0_OF(cg[h], ct[h]) G0_OF(rg[h], rt[h]) }
            const int lo = 16 * g, hi = s_i32_min(t, lo + 16);
            _Pragma("unroll 2") for (int u = lo; u < hi; ++u) {
                const uchar256 pat = PAT(u & 15);
                EACH_HEAD(h) {
                    d0[h][1] = 2 * u; d1[h][1] = 2 * u + 1;
                    const float128 d = pair(v_f32_ld_tnsr_b(d0[h], P), v_f32_ld_tnsr_b(d1[h], P));
                    const float64 cb = ELEM(cg[h], pat), rb = ELEM(rg[h], pat);
                    x[h] = MAC2(d, cb, cb, x[h]); y[h] = MAC2(d, rb, rb, y[h]);
                }
            }
        }
    }
    float128 d[2];
    EACH_HEAD(h) {
        const float64 rb = lane_of(wr[h], t);
        x[h] = MAC2(a[h], G[h], G[h], x[h]);
        d[h] = grid_products(pair(VZ[4 * h] - x[h].v1, VZ[4 * h + 1] - x[h].v2), lane_of(beta, h0 + h));
        y[h] = MAC2(d[h], rb, rb, y[h]);
        y[h] = MAC2(b[h], G[h], G[h], y[h]);
        v_f32_st_tnsr((int5){0, 2 * t, h0 + h, par, 0}, P, d[h].v1);
        v_f32_st_tnsr((int5){0, 2 * t + 1, h0 + h, par, 0}, P, d[h].v2);
        o.of[h].v1 = y[h].v1 + 0.f; o.of[h].v2 = y[h].v2 + 0.f;
    }
    if (t == CHUNK - 1) _Pragma("nounroll") for (int h = 0; h < 2; ++h) next_state(S, KP, P, h0 + h, par, next, keep[h], QK + 4 * KEY(h) + 2, d[h]);
    return o;
}

#ifdef FP8_OUT
#define SCALE tensor scale,
#else
#define SCALE
#endif
#ifdef GDN_SIDES
#define BANK
#else
#define BANK tensor cs,
#endif
void main(tensor qkvz, tensor conv_w, BANK tensor slot, tensor ba, tensor A_log, tensor dt_bias, tensor z, tensor norm_w, tensor cursor, SCALE CHS
          tensor kept, tensor S, tensor KP, tensor P, tensor core)
{
    const int5 idx = get_index_space_offset(), isz = get_index_space_size(), zero = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zero, cursor)), from = s_i32_ld_g(gen_addr(zero, slot));
#ifdef GDN_SIDES
    const tensor cs = kept;
    const int side = get_dim_size(kept, 2) >> 1, into = from < side ? side : 0;
#else
    constexpr int into = 0;
#endif
    const int slots = get_dim_size(S, 3) - 1, t = cur & (CHUNK - 1), par = (cur >> 6) & slots, next = par ^ slots, z0 = get_dim_size(z, 0) - 128 * GDN_HV;
    const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    for (int e = 0; e < 16; ++e) PATS[e] = (float64)pat_of(e);
    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int h0 = 2 * p;
        // sigmoids: SiLU of the convolutions, beta, the gate of the output
#pragma nounroll
        for (int h = 0; h < 2; ++h) {
            const float128 v = conv(qkvz, CHS_ARG conv_w, cs, kept, from, into, 2 * GDN_HK + h0 + h, true);
            VZ[4 * h] = v.v1; VZ[4 * h + 1] = v.v2;
            const float128 g = v_convert_bf16_to_f32_all_b(LDQ(z0 + 128 * (h0 + h), z));
            VZ[4 * h + 2] = GATE(g.v1); VZ[4 * h + 3] = GATE(g.v2);
        }
#pragma nounroll
        for (int i = 0; i < KEYS; ++i) {
            const int kh = (h0 + i) / GDN_REP; const bool keeps = h0 + i == kh * GDN_REP;
            const float128 q = conv(qkvz, CHS_ARG conv_w, cs, kept, from, into, kh, keeps), k = conv(qkvz, CHS_ARG conv_w, cs, kept, from, into, GDN_HK + kh, keeps);
            QK[4 * i] = q.v1; QK[4 * i + 1] = q.v2; QK[4 * i + 2] = k.v1; QK[4 * i + 3] = k.v2;
        }
        const float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zero, ba));
        const float64 beta = v_sigmoid_f32(f.v1);
        // the logarithm: the decay
        const float64 minus_a = -EXPA(v_f32_ld_tnsr_b(zero, A_log)), decay = minus_a * softplus(f.v2 + v_f32_ld_tnsr_b(zero, dt_bias)), eg = EXPG(decay);
        // reciprocal roots: the norm of q and k, on the grid
#pragma nounroll
        for (int i = 0; i < 2 * KEYS; ++i) {
            const float64 ya = QK[2 * i], yb = QK[2 * i + 1];
            const float64 ss = REDUCE64(ya * ya + yb * yb, P8, P4, P2, P1);
            float64 r = v_rsqrt_f32(ss + 1e-6f);
            if ((i & 1) == 0) r = r * 0.08838834764831845f;
            QK[2 * i] = grid_product(ya, r); QK[2 * i + 1] = grid_product(yb, r);
        }
        const Out o = row(S, KP, P, h0, t, par, next, eg, beta);
        // the output's norm, weight and gate
        const float64 wa = v_f32_ld_tnsr_b(zero, norm_w), wb = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w);
        bfloat256 out;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float64 oa = o.of[h].v1, ob = o.of[h].v2;
            const float64 ss = REDUCE64(oa * oa + ob * ob, P8, P4, P2, P1), r = v_rsqrt_f32(ss * (1.0f / 128.0f) + 1e-6f);
            float128 res;
            res.v1 = (oa * r) * wa * VZ[4 * h + 2];
            res.v2 = (ob * r) * wb * VZ[4 * h + 3];
            (h ? out.v2 : out.v1) = v_convert_f32_to_bf16_all_b(res);
        }
#ifdef FP8_OUT
        float64 c0 = v_f32_ld_tnsr_b(zero, scale);
        c0 = v_f32_shuffle_b(c0, (uchar256)0x80, 0, c0);
        c0 = MOVDG_ALL(c0, 0, 0, 0, 0, c0);
        const bfloat128 c = v_convert_f32_to_bf16_all_b(pair(c0, c0));
        out.v1 = v_bf16_mul_b(out.v1, c); out.v2 = v_bf16_mul_b(out.v2, c);
        v_f8_st_tnsr((int5){256 * p, 0, 0, 0, 0}, core, convert_bfloat256_to_minifloat256(out, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#else
        v_bf16_st_tnsr((int5){128 * h0, 0, 0, 0, 0}, core, out.v1);
        v_bf16_st_tnsr((int5){128 * h0 + 128, 0, 0, 0, 0}, core, out.v2);
#endif
    }
}
