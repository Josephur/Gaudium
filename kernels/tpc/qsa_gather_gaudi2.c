// gaudium_qsa_gather: gathered sparse attention core of QSA (Qwen3.8-Flash-Next), step 1 of 4:
// copy each query row's attended keys / values (its selected 4-token blocks + its tail) out of the layer's caches into a fixed-size,
// per-row buffer the MME can read with plain batch GEMMs.
//  in0 qb bf16 {256, GQ*T, NKV}: the pass's q block (attn_prep, one chunk: row hl*T + t of batch g)
//  in1 kcache bf16 {256, C, NKV*nch}, in2 vcache bf16 {256, C, NKV*nch}: the layer's caches, chunk-major (position pos of group g at
//      {pos % C, (pos / C) * NKV + g}); V rows permuted inside 128-row blocks (VPERM, attn_prep)
//  in3 qbm int32 {64, NBW, T}: the selected-block bitmap of gaudium_qsa_select -DBITMAP (lane i / 32 + i of vector s: blocks
//      2048 s + 64 i + k / 2048 s + 64 i + 32 + k, bit k)
//  in4 cursor int32 {1}
//  out0 q2 bf16 {256, GQ, NKV*T}: q of row t, head hl, group g at {., hl, g*T + t} (the GEMM's batch is one (row, group))
//  out1 kg bf16 {256, G, NKV*T}, out2 vg bf16 {256, G, NKV*T}: SLOTS. Row t at p = cursor + coff + t sees nvis = p + 1 positions: nb = nvis / 4
//      complete blocks, a tail of ntail = nvis - 4 nb (< 4). nsel = min(nb, nblk).
//        slots [0, 4 nsel): the attended blocks in ascending block order (sparse row, nb > nblk: the bitmap's nblk blocks; dense row:
//                           blocks 0 .. nb - 1), slot 4r + i = position 4 b_r + i
//        slots [4 nsel, 4 nblk): zero (dense rows only)
//        slots [4 nblk, 4 nblk + ntail): the tail positions 4 nb + i;  slots [4 nblk + ntail, G): zero
//      kg rows in slot order; vg rows permuted like the V cache (VPERM inside 128-slot blocks: G % 128 == 0) so the softmax's
//      interleaving bf16 conversion of P pairs with them. Zero slots are written every launch (no stale data reaches the PV GEMM).
//  scalars: T, coff, nblk, NS, lc (log2 C).   Index space {T, NS}: dim1 slices the nblk + 1 slot blocks (rank ranges) so a decode
//  step with one or three rows still spreads over the TPCs; a point copies q (slice 0), K and V of every kv group for its ranks, so the
//  row's bitmap is scanned once per slice (not once per kv group and K / V: P26, the scan was the gather's cost at long context).
//  The bitmap is read with scalar loads (~0.1 us each when issued one after another, P26): words are loaded 16 at a time, independent
//  loads issued back to back before any is used, and a batch whose popcount ends before the slice's first rank is skipped whole.
//  -DGROUPS build: + scalar until. A row at p < until takes its slots in GROUPS OF EIGHT POSITIONS that lie where the cache has them, so
//  that the matrix engine, which adds eight products a step in slot order, adds what a product over the cache itself adds, less steps of
//  exact zeros. A group is what one such step reads of the V order: blocks 32 g + i and 32 g + i + 16 of 128-position page g (i < 16).
//        group r of the row (ascending in g, then i): slot blocks 32 (r / 16) + r % 16 and + 16, the same two places of a slot page
//        a group is taken if it holds an attended block or the tail; every other position of it and every slot behind the last group
//        holds V = 0 and K = NaN: its score is NaN, which is how gaudium_qsa_sp_softmax -DGROUPS knows it. Behind SLOT_END (qsa_sum.h)
//        that kernel reads no score and K is not written.
//      G holds the most groups a row can have (nblk + 1). Index space dim1 slices the row's blocks, not its groups: where both blocks of
//      a group are attended it is twice the copy. The slots behind the last group are shared by all slices. Other rows as without.
//  -DWIDE_ROWS builds: the two heads of a row lie together, batch 2 t + g, and in vg {2 * 256, G, T} the values of both heads side by side in
//      one row of the slot, so that one matrix product of 16 x 512 takes a row's values where two of 8 x 256 did. (Loads that wait for no
//      store, 32 on their way at a time, were slower on the card: over all cores the copy is near the speed of the HBM.)
//  -DV8 builds: in2 vcache fp8_143, one byte vector a row. The copy holds the BF16 values of its codes, so everything behind it is the same.
#ifdef GROUPS
#include "qsa_sum.h"
#endif
#ifdef WIDE_ROWS
#define OUT_BT(g, t) (2 * (t) + (g))
#define V_COL(g) (256 * (g))
#define V_BT(g, t) (t)
#else
#define OUT_BT(g, t) ((g) * T + (t))
#define V_COL(g) 0
#define V_BT(g, t) OUT_BT(g, t)
#endif
#ifdef V8
// both halves of a row of the V cache: FP8 codes, channel c in byte c, each of which BF16 holds exactly
#define VROW(a_, x_, y_) const bfloat256 x_##y_ = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(a_, vcache), SW_LINEAR); const bfloat128 x_ = x_##y_.v1, y_ = x_##y_.v2
#else
#define VROW(a_, x_, y_) const bfloat128 x_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 128; const bfloat128 y_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 0
#endif
#define VPERM(j) (((j) & ~127) + ((((j) & 127) < 64) ? 2 * ((j) & 127) : 2 * (((j) & 127) - 64) + 1))

void main(tensor qb, tensor kcache, tensor vcache, tensor qbm, tensor cursor, tensor q2, tensor kg, tensor vg,
#ifdef GROUPS
          int T, int coff, int nblk, int NS, int lc, int until)
#else
          int T, int coff, int nblk, int NS, int lc)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int NKV = get_dim_size(qb, 2), GQ = get_dim_size(q2, 1), G = get_dim_size(kg, 1);
    const int RS = (nblk + 1 + NS - 1) / NS;   // slot blocks (ranks) per slice
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const bfloat128 zb = 0;
#ifdef GROUPS
    const short128 quiet = 0x7fc0;
    const bfloat128 none = *(bfloat128*)&quiet;
#endif
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t, nb = (p + 1) >> 2, ntail = p + 1 - 4 * nb;
        const int nsel = nb < nblk ? nb : nblk;
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS, r1 = (r0 + RS) < (nblk + 1) ? (r0 + RS) : (nblk + 1);
#ifndef GROUPS
            if (r0 >= r1) continue;
#endif
            if (s == 0)   // q of this row: GQ heads of every group, rows hl*T + t of batch g -> {., hl, g*T + t}
                for (int g = 0; g < NKV; ++g) for (int h = 0; h < GQ; ++h) {
                    int5 a = {0, h * T + t, g, 0, 0}, o = {0, h, OUT_BT(g, t), 0, 0};
                    bfloat128 x0 = v_bf16_ld_tnsr_b(a, qb); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, qb);
                    v_bf16_st_tnsr(o, q2, x0); o[0] = 128; v_bf16_st_tnsr(o, q2, x1);
                }
            // one attended block b at rank r: K rows (4 consecutive cache rows) and V rows (VPERM'd) of every kv group
#define EMIT(b_, r_) do { const int _q = 4 * (b_), _ch = _q >> lc, _pin = _q - (_ch << lc), _d = 4 * (r_); \
        for (int _g = 0; _g < NKV; ++_g) { const int _bat = _ch * NKV + _g, _bt = OUT_BT(_g, t); \
            int5 _a = {0, _pin, _bat, 0, 0}; \
            bfloat128 _k0 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; bfloat128 _k1 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = _pin + 1; \
            bfloat128 _k2 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; bfloat128 _k3 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = _pin + 2; \
            bfloat128 _k4 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; bfloat128 _k5 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 0; _a[1] = _pin + 3; \
            bfloat128 _k6 = v_bf16_ld_tnsr_b(_a, kcache); _a[0] = 128; bfloat128 _k7 = v_bf16_ld_tnsr_b(_a, kcache); \
            int5 _v = {0, VPERM(_pin), _bat, 0, 0}; \
            VROW(_v, _v0, _v1); _v[1] = VPERM(_pin + 1); \
            VROW(_v, _v2, _v3); _v[1] = VPERM(_pin + 2); \
            VROW(_v, _v4, _v5); _v[1] = VPERM(_pin + 3); \
            VROW(_v, _v6, _v7); \
            int5 _o = {0, _d, _bt, 0, 0}; v_bf16_st_tnsr(_o, kg, _k0); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k1); _o[0] = 0; _o[1] += 1; \
            v_bf16_st_tnsr(_o, kg, _k2); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k3); _o[0] = 0; _o[1] += 1; \
            v_bf16_st_tnsr(_o, kg, _k4); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k5); _o[0] = 0; _o[1] += 1; \
            v_bf16_st_tnsr(_o, kg, _k6); _o[0] = 128; v_bf16_st_tnsr(_o, kg, _k7); \
            int5 _w = {V_COL(_g), VPERM(_d), V_BT(_g, t), 0, 0}; v_bf16_st_tnsr(_w, vg, _v0); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, _v1); \
            _w[0] = V_COL(_g); _w[1] = VPERM(_d + 1); v_bf16_st_tnsr(_w, vg, _v2); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, _v3); \
            _w[0] = V_COL(_g); _w[1] = VPERM(_d + 2); v_bf16_st_tnsr(_w, vg, _v4); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, _v5); \
            _w[0] = V_COL(_g); _w[1] = VPERM(_d + 3); v_bf16_st_tnsr(_w, vg, _v6); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, _v7); } } while (0)
#define ZSLOT(j_) do { const int _j = (j_); for (int _g = 0; _g < NKV; ++_g) { const int _bt = OUT_BT(_g, t); \
        int5 _o = {0, _j, _bt, 0, 0}; v_bf16_st_tnsr(_o, kg, zb); _o[0] = 128; v_bf16_st_tnsr(_o, kg, zb); \
        int5 _w = {V_COL(_g), VPERM(_j), V_BT(_g, t), 0, 0}; v_bf16_st_tnsr(_w, vg, zb); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, zb); } } while (0)
#ifdef GROUPS
// a slot row without a position
#define NSLOT(j_) do { const int _j = (j_); for (int _g = 0; _g < NKV; ++_g) { const int _bt = OUT_BT(_g, t); \
        int5 _o = {0, _j, _bt, 0, 0}; v_bf16_st_tnsr(_o, kg, none); _o[0] = 128; v_bf16_st_tnsr(_o, kg, none); \
        int5 _w = {V_COL(_g), VPERM(_j), V_BT(_g, t), 0, 0}; v_bf16_st_tnsr(_w, vg, zb); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, zb); } } while (0)
// a slot row whose score nothing reads
#define VSLOT(j_) do { const int _j = (j_); for (int _g = 0; _g < NKV; ++_g) { \
        int5 _w = {V_COL(_g), VPERM(_j), V_BT(_g, t), 0, 0}; v_bf16_st_tnsr(_w, vg, zb); _w[0] = V_COL(_g) + 128; v_bf16_st_tnsr(_w, vg, zb); } } while (0)
#define EACH _Pragma("clang loop unroll(disable)")
#define VBLOCK(r_) do { EACH for (int _r = 4 * (r_); _r < 4 * (r_) + 4; ++_r) VSLOT(_r); } while (0)
#define NBLOCK(r_) do { EACH for (int _r = 4 * (r_); _r < 4 * (r_) + 4; ++_r) NSLOT(_r); } while (0)
            if (p < until) {
                // a slice takes the groups whose first block has a rank in [r0, r1): every slice copies the same number of blocks
                const int GS = G >> 3, blocks = nsel + (ntail > 0), RB = (blocks + NS - 1) / NS, b0 = s * RB, b1 = b0 + RB;
                const int npg = (p >> 7) + 1, dense = nb <= nblk, end = SLOT_END(p, G);
                if (!dense) for (int gs = 0; gs < (npg + 63) >> 6; ++gs) {
                    int5 pc0 = {0, gs, t, 0, 0}; prefetch((__global__ void*)gen_addr(pc0, qbm)); pc0[0] = 32; prefetch((__global__ void*)gen_addr(pc0, qbm)); }
                int cnt = 0, rank = 0;                // groups and blocks of the pages before this one
                for (int pg = 0; pg < npg; pg += 16) {
                    // the attended blocks of 16 pages, 32 a word
                    unsigned w[16];
                    if (dense) {
#pragma unroll
                        for (int u = 0; u < 16; ++u) { const int left = nb - 32 * (pg + u); w[u] = left >= 32 ? 0xFFFFFFFFu : left <= 0 ? 0u : (1u << left) - 1u; }
                    } else {
#pragma unroll
                        for (int u = 0; u < 8; ++u) { int5 wa = {((pg & 63) >> 1) + u, pg >> 6, t, 0, 0}, wb = {32 + ((pg & 63) >> 1) + u, pg >> 6, t, 0, 0};
                            w[2 * u] = s_u32_ld_g(gen_addr(wa, qbm)); w[2 * u + 1] = s_u32_ld_g(gen_addr(wb, qbm)); }
#pragma unroll
                        for (int u = 0; u < 16; ++u) if (pg + u >= npg) w[u] = 0u;
                    }
                    if (ntail > 0 && (nb >> 5) >= pg && (nb >> 5) < pg + 16) w[(nb >> 5) - pg] |= 1u << (nb & 31);
                    // (word by word only where the slice has groups: that is the longer part of a copy of one row)
                    int bl = 0, gr = 0;
#pragma unroll
                    for (int u = 0; u < 16; ++u) { bl += (int)s_u32_popcnt(w[u], SW_COUNT_ONES); gr += (int)s_u32_popcnt((w[u] | (w[u] >> 16)) & 0xFFFFu, SW_COUNT_ONES); }
                    if (rank + bl <= b0 || rank >= b1) { rank += bl; cnt += gr; continue; }
                    for (int u = 0; u < 16; ++u) {
                        const unsigned x = w[u];
                        unsigned m = (x | (x >> 16)) & 0xFFFFu;
                        const int pc = (int)s_u32_popcnt(x, SW_COUNT_ONES);
                        if (rank + pc <= b0 || rank >= b1) { rank += pc; cnt += (int)s_u32_popcnt(m, SW_COUNT_ONES); continue; }
                        while (m != 0) {
                            const int i = (int)s_u32_find_first(m, SW_FIND_ONE | SW_LSB);
                            m = m & (m - 1u);
                            const int first = rank;
                            rank += (int)(((x >> i) & 1u) + ((x >> (i + 16)) & 1u));
                            if (first >= b0 && first < b1) {
                                const int slot = 32 * (cnt >> 4) + (cnt & 15);
                                for (int h = 0; h < 2; ++h) {
                                    const int b = 32 * (pg + u) + i + 16 * h, r = slot + 16 * h;
                                    if (((x >> (i + 16 * h)) & 1u) == 0) NBLOCK(r);
                                    else if (b != nb) EMIT(b, r);
                                    else {
                                    for (int k = 0; k < 4; ++k) {
                                        if (k >= ntail) { NSLOT(4 * r + k); continue; }
                                        const int q = 4 * nb + k, ch = q >> lc, pin = q - (ch << lc), j = 4 * r + k;
                                        for (int g = 0; g < NKV; ++g) { const int bat = ch * NKV + g, bt = OUT_BT(g, t);
                                            int5 a = {0, pin, bat, 0, 0}, o = {0, j, bt, 0, 0};
                                            bfloat128 x0 = v_bf16_ld_tnsr_b(a, kcache); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, kcache);
                                            v_bf16_st_tnsr(o, kg, x0); o[0] = 128; v_bf16_st_tnsr(o, kg, x1);
                                            int5 av = {0, VPERM(pin), bat, 0, 0}, ov = {V_COL(g), VPERM(j), V_BT(g, t), 0, 0};
                                            VROW(av, y0, y1);
                                            v_bf16_st_tnsr(ov, vg, y0); ov[0] = V_COL(g) + 128; v_bf16_st_tnsr(ov, vg, y1); }
                                    }
                                    }
                                }
                            }
                            ++cnt;
                        }
                    }
                }
                const int RG = (GS - cnt + NS - 1) / NS, g0 = cnt + s * RG, g1 = (g0 + RG) < GS ? (g0 + RG) : GS;
                for (int r = g0; r < g1; ++r) {
                    const int slot = 32 * (r >> 4) + (r & 15);
                    EACH for (int q = slot; q <= slot + 16; q += 16) if (4 * slot < end) NBLOCK(q); else VBLOCK(q);
                }
                continue;
            }
            // the slots behind the tail, shared by all slices: the softmax reads no score there, so they get no key
            const int z = 4 * nblk + 4, zs = (G - z + NS - 1) / NS, z0 = z + s * zs, z1 = (z0 + zs) < G ? (z0 + zs) : G;
            for (int j = z0; j < z1; ++j) VSLOT(j);
            if (r0 >= r1) continue;
#endif
            const int re = r1 < nsel ? r1 : nsel;   // ranks [r0, re) are attended blocks
            if (r0 < re) {
#ifndef GROUPS   // (a row at or behind `until`, at least one chunk of the cache, has more blocks than it picks)
                if (nb <= nblk) { for (int r = r0; r < re; ++r) EMIT(r, r); }
                else
#endif
                {
                    const int ngs = (nb + 2047) >> 11;
                    for (int gs = 0; gs < ngs; ++gs) { int5 pc0 = {0, gs, t, 0, 0}; prefetch((__global__ void*)gen_addr(pc0, qbm)); pc0[0] = 32; prefetch((__global__ void*)gen_addr(pc0, qbm)); }
                    int cnt = 0;
                    for (int gs = 0; gs < ngs && cnt < re; ++gs) {
                        for (int ib = 0; ib < 32 && cnt < re; ib += 8) {
                            // 16 words = blocks 2048 gs + 64 ib .. + 511 in ascending order: lane ib + u (even), 32 + ib + u (odd)
                            unsigned w[16];
#pragma unroll
                            for (int u = 0; u < 8; ++u) { int5 wa = {ib + u, gs, t, 0, 0}, wb = {32 + ib + u, gs, t, 0, 0};
                                w[2 * u] = s_u32_ld_g(gen_addr(wa, qbm)); w[2 * u + 1] = s_u32_ld_g(gen_addr(wb, qbm)); }
                            int pcs = 0;
#pragma unroll
                            for (int u = 0; u < 16; ++u) pcs += (int)s_u32_popcnt(w[u], SW_COUNT_ONES);
                            if (cnt + pcs <= r0) { cnt += pcs; continue; }
                            for (int u = 0; u < 16 && cnt < re; ++u) {
                                unsigned x = w[u];
                                const int pc = (int)s_u32_popcnt(x, SW_COUNT_ONES);
                                if (cnt + pc <= r0) { cnt += pc; continue; }
                                const int base = 2048 * gs + 64 * (ib + (u >> 1)) + 32 * (u & 1);
                                while (x != 0 && cnt < re) {
                                    const int k = (int)s_u32_find_first(x, SW_FIND_ONE | SW_LSB);
                                    x = x & (x - 1u);
                                    if (cnt >= r0) EMIT(base + k, cnt);
                                    ++cnt;
                                }
                            }
                        }
                    }
                }
            }
#ifndef GROUPS
            // zero slot blocks of the dense rows' unused ranks
            { const int z0 = r0 > nsel ? r0 : nsel, z1 = r1 < nblk ? r1 : nblk;
              for (int r = z0; r < z1; ++r) { ZSLOT(4 * r); ZSLOT(4 * r + 1); ZSLOT(4 * r + 2); ZSLOT(4 * r + 3); } }
#endif
            // the tail (rank nblk) and the pad slots
            if (r1 == nblk + 1) {
                for (int i = 0; i < 4; ++i) {
                    const int j = 4 * nblk + i;
                    if (i < ntail) {
                        const int q = 4 * nb + i, ch = q >> lc, pin = q - (ch << lc);
                        for (int g = 0; g < NKV; ++g) { const int bat = ch * NKV + g, bt = OUT_BT(g, t);
                            int5 a = {0, pin, bat, 0, 0}, o = {0, j, bt, 0, 0};
                            bfloat128 x0 = v_bf16_ld_tnsr_b(a, kcache); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, kcache);
                            v_bf16_st_tnsr(o, kg, x0); o[0] = 128; v_bf16_st_tnsr(o, kg, x1);
                            int5 av = {0, VPERM(pin), bat, 0, 0}, ov = {V_COL(g), VPERM(j), V_BT(g, t), 0, 0};
                            VROW(av, y0, y1);
                            v_bf16_st_tnsr(ov, vg, y0); ov[0] = V_COL(g) + 128; v_bf16_st_tnsr(ov, vg, y1); }
                    } else ZSLOT(j);
                }
#ifndef GROUPS
                for (int j = 4 * nblk + 4; j < G; ++j) ZSLOT(j);
#endif
            }
        }
    }
}
