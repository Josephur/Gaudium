// Grouped draft head: score only the output rows that can win. The rows of a language-model head are stored group by group
// (similar rows together, computed at load), each group in tiles of 16 rows. A draft step
//   1. scores the group centres on the MME (one small FP8 matrix),
//   2. G_PICK finds the best groups that fill the list and writes them as bits,
//   3. G_LIST turns the bits into a list of tiles,
//   4. G_SCORE scores the fixed tiles, the tiles of the text's own recent rare tokens (from the host) and the listed tiles, and names the full-vocabulary token of every score.
// The shared sampler (draft_shortlist_head_gaudi2.c) draws from these scores with G_SCORE's token table. Drafts only: a missed
// winner costs an accepted token, never a wrong one.
//
// Group order in every per-group table is the order of a converted bf16 vector: entry 64 h + l belongs to group
// 128 (h >> 1) + 2 l + (h & 1). K = groups, a multiple of 128 up to 4096.
//   -DG_PICK  (draft_group_pick_gaudi2.o):  in0 raw bf16 {K, T}, in1 scale bf16 {K}, in2 tiles bf16 {K} (both in plain group order)
//             -> out0 bits i32 {64, 4, T}: planes 0, 1 = groups at or above the high threshold (they fit in the list together),
//                planes 2, 3 = groups between both thresholds (the list ends among them); lanes i and 32 + i of plane p hold the
//                bits of table entries 64 h .. 64 h + 63, h = 32 (p & 1) + i.
//             Scalar: tiles in the list. Index space {T}.
//   -DG_LIST  (draft_group_list_gaudi2.o):  in0 bits, in1 table i32 {K} (first tile << 12 | tiles, table order)
//             -> out0 list i32 {N, T}, N a multiple of 64 up to 512. Index space {T}.
//   -DG_SCORE (draft_group_score_gaudi2.o): in0 h f8 {C}, in1 act_scale f32 {64}, in2 w f8 {C, 16 tiles},
//             in3 meta i32 {64, 2, tiles} (plane 0 = token ids, -1 = no row; plane 1 = scales as f32; lanes 4 i .. 4 i + 3 hold the
//             tile's row (i >> 2) + 4 ((i >> 1) & 1) + 8 (i & 1): the place where the kernel's sums end up), in4 recent i32 {R}
//             (tiles, -1 = none), in5 list i32 {N}
//             -> out0 logits bf16 {V}, out1 ids i32 {V} (even/odd interleaved 128-blocks), V = 16 (fixed + R + N).
//             Scalar: fixed tiles. Index space {V / 128}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define DG_F(a, s0, s1, s2, s3) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define DG_I(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define TILE 16

static inline uchar256 lane_pat(uchar256 src) { return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define LANE_PATS \
    const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15; \
    const uchar256 P8 = lane_pat(l16 ^ 8), P4 = lane_pat(l16 ^ 4), P2 = lane_pat(l16 ^ 2), P1 = lane_pat(l16 ^ 1);

#if defined(G_PICK)
#define MAX_H 64
#define STEPS 14
__local__ float64 S[MAX_H];
__local__ float64 N[MAX_H];

#define RED_F(a, OP) ({ float64 _a = (a); _a = OP(_a, DG_F(_a, 1, 2, 3, 0)); _a = OP(_a, DG_F(_a, 2, 3, 0, 1)); \
    _a = OP(_a, v_f32_shuffle_b(_a, P8, 0, _a)); _a = OP(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = OP(_a, v_f32_shuffle_b(_a, P2, 0, _a)); _a = OP(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })
#define ADD(a, b) ((a) + (b))
// the bits of 32 neighbouring lanes in each of them
#define OR32(a) ({ int64 _a = (a); _a = _a | DG_I(_a, 1, 0, 3, 2); _a = _a | v_i32_shuffle_b(_a, P8, 0, _a); \
    _a = _a | v_i32_shuffle_b(_a, P4, 0, _a); _a = _a | v_i32_shuffle_b(_a, P2, 0, _a); _a = _a | v_i32_shuffle_b(_a, P1, 0, _a); _a; })

void main(tensor raw, tensor scale, tensor tiles, tensor bits, int budget)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    LANE_PATS
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 bit = v_i32_shl_b((int64)1, lane & 31);
    const int NH = s_i32_min(get_dim_size(raw, 0) / 64, MAX_H);
    const float64 want = (float)budget;
    const float64 low = -1e30f, high = 1e30f;

    // Overlap independent pairs of group loads and bitmap reductions.
#pragma unroll 4
    for (int h = 0; h < NH; h += 2) {
        const int5 c = {64 * h, 0, 0, 0, 0};
        const float128 n = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, tiles));
        N[h] = n.v1; N[h + 1] = n.v2;
    }
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        float64 mx = low, mn = high;
#pragma unroll 4
        for (int h = 0; h < NH; h += 2) {
            const int5 c = {64 * h, t, 0, 0, 0}, s = {64 * h, 0, 0, 0, 0};
            const float128 r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, raw));
            const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(s, scale));
            float64 a = r.v1 * w.v1, b = r.v2 * w.v2;
            // (a score that is no number, or none of use, is the worst score and stays out of the bounds: one of them would
            // stretch the range until the search cannot tell the others apart)
            a = v_f32_sel_geq_f32_b(a, low, a, low); b = v_f32_sel_geq_f32_b(b, low, b, low);
            a = v_f32_min_b(a, high); b = v_f32_min_b(b, high);
            S[h] = a; S[h + 1] = b;
            mx = v_f32_max_b(mx, v_f32_max_b(a, b)); mn = v_f32_min_b(mn, v_f32_min_b(v_f32_sel_leq_f32_b(a, low, high, a), v_f32_sel_leq_f32_b(b, low, high, b)));
        }
        mx = RED_F(mx, v_f32_max_b); mn = v_f32_min_b(RED_F(mn, v_f32_min_b), mx);
        // The groups at or above hi fit in the list, those at or above lo do not (all groups together are more than the list).
        float64 lo = mn, hi = mx + v_f32_max_b((mx - mn) * 0.0001f, v_f32_abs_b(mx) * 0.0001f + 1e-20f);
        for (int s = 0; s < STEPS; ++s) {
            const float64 mid = (lo + hi) * 0.5f;
            float64 s0 = 0.0f, s1 = 0.0f;
            const int batches = NH / 16;
            for (int i = 0; i < batches; ++i) {
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    const int h = 16 * i + j;
                    s0 += v_f32_sel_geq_f32_b(S[h], mid, N[h], 0.0f);
                    s1 += v_f32_sel_geq_f32_b(S[h + 1], mid, N[h + 1], 0.0f);
                }
            }
            for (int h = 16 * batches; h < NH; h += 2) {
                s0 += v_f32_sel_geq_f32_b(S[h], mid, N[h], 0.0f);
                s1 += v_f32_sel_geq_f32_b(S[h + 1], mid, N[h + 1], 0.0f);
            }
            const float64 sum = RED_F(s0 + s1, ADD);
            hi = v_f32_sel_leq_f32_b(sum, want, mid, hi);
            lo = v_f32_sel_leq_f32_b(sum, want, lo, mid);
        }
        int64 o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        const int64 at = lane & 31;
#pragma unroll 4
        for (int h = 0; h < NH; h += 2) {
            const float64 x = S[h], y = S[h + 1];
            const int64 a = OR32(v_i32_sel_geq_f32_b(x, hi, bit, 0)), b = OR32(v_i32_sel_geq_f32_b(y, hi, bit, 0));
            const int64 c = OR32(v_i32_sel_geq_f32_b(x, lo, bit, 0)) & ~a, d = OR32(v_i32_sel_geq_f32_b(y, lo, bit, 0)) & ~b;
            const int at_h = h & 31;
            int64 top = v_i32_sel_eq_i32_b(at, at_h, a, h < 32 ? o0 : o1), rest = v_i32_sel_eq_i32_b(at, at_h, c, h < 32 ? o2 : o3);
            top = v_i32_sel_eq_i32_b(at, at_h + 1, b, top); rest = v_i32_sel_eq_i32_b(at, at_h + 1, d, rest);
            if (h < 32) { o0 = top; o2 = rest; } else { o1 = top; o3 = rest; }
        }
        int5 o = {0, 0, t, 0, 0};
        v_i32_st_tnsr(o, bits, o0); o[1] = 1; v_i32_st_tnsr(o, bits, o1);
        o[1] = 2; v_i32_st_tnsr(o, bits, o2); o[1] = 3; v_i32_st_tnsr(o, bits, o3);
    }
}

#elif defined(G_LIST)
#define MAX_H 64
__local__ int64 TAB[MAX_H];

// The listed groups among the 16 lanes of dual group q: each fills its run of places in the list.
#define HITS(q, word) { unsigned m = (word); if (m != 0) { const int64 dg = DG_I(tab, q, q, q, q); do { \
        const int l = (int)s_u32_find_first(m, SW_FIND_ONE | SW_LSB); m = m & (m - 1u); \
        const uchar256 pat = (unsigned char)(((l & 7) | ((l >> 3) << 5)) | 0x80); \
        const int64 e = v_i32_shuffle_b(dg, pat, 0, dg); \
        const uint64 n = as_uint64(e & 4095); const int64 first = v_i32_shr_b(e, 12) + at; \
        PUT(0) PUT(1) PUT(2) PUT(3) PUT(4) PUT(5) PUT(6) PUT(7) \
        at = at - as_int64(n); } while (m != 0); } }
#define PUT(o_) L##o_ = v_i32_sel_less_u32_b(as_uint64(at + 64 * o_), n, first + 64 * o_, L##o_);

void main(tensor bits, tensor table, tensor list)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const int NH = s_i32_min(get_dim_size(table, 0) / 64, MAX_H);
    const int NL = get_dim_size(list, 0) / 64;
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t)
        for (int p = 0; p < 4; ++p) {
            int5 a = {0, p, t, 0, 0};
            prefetch((__global__ void*)gen_addr(a, bits)); a[0] = 32; prefetch((__global__ void*)gen_addr(a, bits));
        }
    for (int h = 0; h < MAX_H; ++h) TAB[h] = 0;
    for (int h = 0; h < NH; ++h) { const int5 c = {64 * h, 0, 0, 0, 0}; TAB[h] = v_i32_ld_tnsr_b(c, table); }

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        int64 L0 = 0, L1 = 0, L2 = 0, L3 = 0, L4 = 0, L5 = 0, L6 = 0, L7 = 0;
        int64 at = lane;   // the lane's place in the list, counted from the group's first tile
        for (int p = 0; p < 4; ++p) {
            for (int i = 0; i < 32; i += 4) {
                unsigned x[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { const int5 a = {i + (u >> 1) + 32 * (u & 1), p, t, 0, 0}; x[u] = s_u32_ld_g(gen_addr(a, bits)); }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int64 tab = TAB[32 * (p & 1) + i + (u >> 1)];
                    if (u & 1) { HITS(2, x[u] & 0xFFFFu) HITS(3, x[u] >> 16) } else { HITS(0, x[u] & 0xFFFFu) HITS(1, x[u] >> 16) }
                }
            }
        }
#define OUT(o_) if (o_ < NL) { const int5 c = {64 * o_, t, 0, 0, 0}; v_i32_st_tnsr(c, list, L##o_); }
        OUT(0) OUT(1) OUT(2) OUT(3) OUT(4) OUT(5) OUT(6) OUT(7)
#undef OUT
    }
}

#elif defined(G_SCORE)
#define MAX_C 32   // C <= 8192
#define NONE (-1e30f)
__local__ minifloat256 H[MAX_C];

#define SUM8(a, b) ((((a).v1 + (b).v1) + ((a).v2 + (b).v2)) + (((a).v3 + (b).v3) + ((a).v4 + (b).v4)))
// {x0 + x1 | y0 + y1 | x2 + x3 | y2 + y3} by dual group; FOLD_DG then makes one dual group of each of four rows
#define PAIR_DG(x, y) ({ const float64 _x = (x), _y = (y); \
    v_f32_mov_dual_group_all_b(_y, 0xFFFFFFFF, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), _x) \
  + v_f32_mov_dual_group_all_b(_x, 0xFFFFFFFF, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), _y); })
// {x's groups 0 and 1 | y's groups 0 and 1} + {x's groups 2 and 3 | y's groups 2 and 3}
#define FOLD_DG(x, y) ({ const float64 _x = (x), _y = (y); \
    v_f32_mov_dual_group_all_b(_y, 0xFFFFFFFF, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), _x) \
  + v_f32_mov_dual_group_all_b(_x, 0xFFFFFFFF, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), _y); })
// x folded onto the lanes whose bit m is clear, y onto the others
#define FOLD(x, y, m, P) ({ const float64 _x = (x), _y = (y); const float64 _xs = v_f32_shuffle_b(_x, P, 0, _x), _ys = v_f32_shuffle_b(_y, P, 0, _y); \
    v_f32_sel_eq_i32_b(m, 0, _x + _xs, _y + _ys); })

void main(tensor h, tensor act_scale, tensor w, tensor meta, tensor recent, tensor list, tensor logits, tensor ids, int fixed)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    LANE_PATS
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 mine = lane & 3, bit8 = lane & 8, bit4 = lane & 4;
    const int NC = s_i32_min(get_dim_size(h, 0) / 256, MAX_C);
    const int named = fixed + get_dim_size(recent, 0);
    const int5 zero = {0, 0, 0, 0, 0};
    const float64 sx = v_f32_ld_tnsr_b(zero, act_scale);
    for (int k = 0; k < NC; ++k) { const int5 c = {256 * k, 0, 0, 0, 0}; H[k] = v_f8_ld_tnsr_b(c, h); }

    for (int b = idx[0]; b < idx[0] + isz[0]; ++b) {
        float128 out; int64 id0 = -1, id1 = -1;
        out.v1 = NONE; out.v2 = NONE;
        for (int j = 0; j < 8; ++j) {
            // Empty slots retain the initial sentinel without reading tile zero.
            const int p = 8 * b + j;
            const int5 r = {p - fixed, 0, 0, 0, 0}, listed = {p - named, 0, 0, 0, 0};
            const int t = p < fixed ? p : p < named ? s_i32_ld_g(gen_addr(r, recent)) : s_i32_ld_g(gen_addr(listed, list));
            if (t < 0) continue;
            const int5 m0 = {0, 0, t, 0, 0}, m1 = {0, 1, t, 0, 0};
            const int64 id = v_i32_ld_tnsr_b(m0, meta);
            const float64 scale = as_float64(v_i32_ld_tnsr_b(m1, meta)) * sx;
            float64 four[4];
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                // Interleave four adjacent rows while reusing each hidden
                // vector. Keep the odd/even sums and reduction order intact.
                const int base = TILE * t + 4 * g;
                float256 a0, a1, b0, b1, c0, c1, d0, d1;
                a0.v1 = a0.v2 = a0.v3 = a0.v4 = 0.0f;
                a1 = b0 = b1 = c0 = c1 = d0 = d1 = a0;
#define ACCUMULATE(k_, parity_) { \
                    const int col = 256 * (k_); \
                    const minifloat256 x = H[k_]; \
                    a##parity_ = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(((int5){col, base + 0, 0, 0, 0}), w), x, a##parity_); \
                    b##parity_ = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(((int5){col, base + 1, 0, 0, 0}), w), x, b##parity_); \
                    c##parity_ = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(((int5){col, base + 2, 0, 0, 0}), w), x, c##parity_); \
                    d##parity_ = v_f8_mac_acc32_b(v_f8_ld_tnsr_b(((int5){col, base + 3, 0, 0, 0}), w), x, d##parity_); \
                }
                const int batches = NC / 4;
                for (int p = 0; p < batches; ++p) {
                    ACCUMULATE(4 * p + 0, 0)
                    ACCUMULATE(4 * p + 1, 1)
                    ACCUMULATE(4 * p + 2, 0)
                    ACCUMULATE(4 * p + 3, 1)
                }
                if (NC & 2) {
                    const int k = 4 * batches;
                    ACCUMULATE(k, 0)
                    ACCUMULATE(k + 1, 1)
                }
                if (NC & 1) { ACCUMULATE(NC - 1, 0) }
#undef ACCUMULATE
                const float64 ab = PAIR_DG(SUM8(a0, a1), SUM8(b0, b1));
                const float64 cd = PAIR_DG(SUM8(c0, c1), SUM8(d0, d1));
                four[g] = FOLD_DG(ab, cd);
            }
            const float64 e0 = FOLD(four[0], four[1], bit8, P8), e1 = FOLD(four[2], four[3], bit8, P8);
            float64 sums = FOLD(e0, e1, bit4, P4);
            sums = sums + v_f32_shuffle_b(sums, P2, 0, sums);
            sums = sums + v_f32_shuffle_b(sums, P1, 0, sums);
            const float64 l = v_f32_sel_less_i32_b(id, 0, NONE, sums * scale);   // (a place without a row can never win)
            if (j < 4) { out.v1 = v_f32_sel_eq_i32_b(mine, j, l, out.v1); id0 = v_i32_sel_eq_i32_b(mine, j, id, id0); }
            else { out.v2 = v_f32_sel_eq_i32_b(mine, j - 4, l, out.v2); id1 = v_i32_sel_eq_i32_b(mine, j - 4, id, id1); }
        }
        int5 o = {128 * b, 0, 0, 0, 0};
        v_bf16_st_tnsr(o, logits, v_convert_f32_to_bf16_all_b(out, SW_RHNE));
        v_i32_st_tnsr(o, ids, id0); o[0] = 128 * b + 64; v_i32_st_tnsr(o, ids, id1);
    }
}
#endif
