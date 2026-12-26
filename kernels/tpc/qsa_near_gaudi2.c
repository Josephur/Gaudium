// The copy of QSA's gathered attention for a step of few rows (gaudium_qsa_gather puts every row's picked blocks one behind the other, keys
// and values alike). Here a row at p < until takes its VALUES in groups of eight positions that lie where the cache has them, so that the
// matrix engine, which adds eight products a step in slot order, adds what a product over the cache itself adds, less steps of exact zeros.
// A group is what one such step reads of the V order: blocks 32 o + i and 32 o + i + 16 of 128-position page o (i < 16). The order of the
// keys changes no score, so they stay packed.
//  in0 qb bf16 {256, GQ*T, NKV}, in1 kcache, in2 vcache bf16 {256, C, NKV*nch}, in3 qbm, in4 ranks, in5 cursor
//  out0 q2 bf16 {256, GQ, NKV*T}, out1 kg bf16 {256, GK, NKV*T}, out2 vg bf16 {NKV*256, G, T}, out3 map int32 {64, 10, T}
//  qbm int32 {64, NBW, T}: the picked blocks (gaudium_qsa_select -DBITMAP): word o in block order, blocks 32 o + k, is lane (o % 64) / 2 +
//      32 (o % 2) of vector o / 64. ranks int32 {64, NBW, T}: beside every word the blocks (low half) and the groups (high half) of the words
//      before it, so that a slice finds its first block without counting from the front.
//  The two heads of a row lie together: batch 2 t + g, and in vg side by side in one row.
//  Row t at p = cursor + coff + t: nb = (p + 1) / 4 whole blocks, a tail of ntail = p + 1 - 4 nb positions (block nb), nsel = min(nb, nblk).
//    p < until: groups in ascending order, group c in slot blocks 32 (c / 16) + c % 16 and + 16 of vg. A half nobody picked is NOT written: vg
//        lies in a place that only ever holds values, and the probability there is 0. In kg slot block c holds the group's first block, and
//        behind all groups lie the second blocks of the groups that have two, so blocks fill it without a hole.
//        map tells the softmax how to spread the packed blocks (qsa_sp_softmax_gaudi2.c -DNEAR): word c is PLACE(c, r) of a group whose second
//        block is slot block r of kg, 8 if its one block is its upper half, 0 if its lower. Word 576 + g = the groups with two blocks before
//        group 16 g, word 576 + 40 = the number of groups: two cache lines hold all the softmax needs as scalars.
//    p >= until: as gaudium_qsa_gather: blocks in ascending order, the tail in slot block nblk.
//    The open block's positions behind p get a key of NaN and no value. Slot blocks without a block are not written.
//  A scalar load that misses its cache costs about as much as copying two blocks (measured: rounds of loads that wait for each other made
//  this copy half as slow again). So all lines of both tables a row below until can need are asked for together with the cursor.
//  scalars: T, coff, nblk, NS, lc (log2 C), until.   Index space {T, NS}: every slice copies the same number of blocks.
//  -DV8 build: in2 vcache fp8_143, one byte vector a row. The copy holds the BF16 values of its codes, so everything behind it is the same.
// Where the softmax finds block r for group c. It holds the sixteen blocks its page of sixteen groups needs, each at q = r % 16: in
// the low halves dual group d has blocks 4 d .. 4 d + 3, in the high halves those of dual group d ^ 2, eight lanes per group and four a block.
// So block q lies in the group's own dual group or in the next one. The word is a shuffle pattern for 16-bit lanes: the high half of a
// lane takes halfword 8 (q % 2) + h (+ twice the lane) of group (q >> 1) % 2, the low half nothing. A lane that takes nothing ignores its index,
// so the lowest three bits say which shuffle the word is for: 1 + group + 2 * (next dual group).
#define PLACE(c_, r_) ({ const int _q = (r_) & 15, _d = ((c_) & 15) >> 2, _n = ((_q >> 2) ^ _d) & 1, _s = (_d + _n) & 3, _e = (_q >> 1) & 1; \
        const int _b = 0x80 | (_e << 5) | ((_q & 1) << 3) | (((_q >> 3) ^ (_s >> 1)) & 1); \
        (int)(((unsigned)_b << 24) | ((unsigned)_b << 16) | ((unsigned)_e << 13) | ((unsigned)_e << 5) | (unsigned)(1 + _e + 2 * _n)); })
#define OUT_BT(g, t) (2 * (t) + (g))
#ifdef V8
// both halves of a row of the V cache: FP8 codes, channel c in byte c, each of which BF16 holds exactly
#define VROW(a_, x_, y_) const bfloat256 x_##y_ = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(a_, vcache), SW_LINEAR); const bfloat128 x_ = x_##y_.v1, y_ = x_##y_.v2
#else
#define VROW(a_, x_, y_) const bfloat128 x_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 128; const bfloat128 y_ = v_bf16_ld_tnsr_b(a_, vcache); a_[0] = 0
#endif
#define VPERM(j) (((j) & ~127) + ((((j) & 127) < 64) ? 2 * ((j) & 127) : 2 * (((j) & 127) - 64) + 1))
#define AT(o_) {(((o_) & 63) >> 1) + 32 * ((o_) & 1), (o_) >> 6, t, 0, 0}
#define LOADW(o_, x_) ({ int5 _a = AT(o_); s_u32_ld_g(gen_addr(_a, x_)); })
#define ONES(x_) ((int)s_u32_popcnt((x_), SW_COUNT_ONES))
#define PAIRS(x_) (((x_) | ((x_) >> 16)) & 0xFFFFu)
// picked blocks of word o: all below nb in a dense row; the open block counts
#define WORD(o_) ({ const int _o = (o_); unsigned _x; if (dense) { const int _l = nb - 32 * _o; _x = _l >= 32 ? 0xFFFFFFFFu : _l <= 0 ? 0u : (1u << _l) - 1u; } else _x = LOADW(_o, qbm); \
        if (ntail > 0 && _o == (nb >> 5)) _x |= 1u << (nb & 31); _x; })
// Block b_ into slot block rk_ of the keys and rv_ of the values. A block's four rows lie two apart in the V order.
#define ONCE _Pragma("clang loop unroll(disable)")
// both lines of vector l_ of a table
#define ASK(l_, x_) { int5 _a = {0, l_, t, 0, 0}; prefetch((__global__ void*)gen_addr(_a, x_)); _a[0] = 32; prefetch((__global__ void*)gen_addr(_a, x_)); }
#define L(a_, x_) v_bf16_ld_tnsr_b(a_, x_)
#define S(o_, x_, v_) v_bf16_st_tnsr(o_, x_, v_)
#define EMIT(b_, rk_, rv_) do { const int _q = 4 * (b_), _ch = _q >> lc, _pin = _q - (_ch << lc); \
        if ((b_) != nb) { for (int _g = 0; _g < NKV; ++_g) { \
            int5 _a = {0, _pin, _ch * NKV + _g, 0, 0}, _v = {0, VPERM(_pin), _ch * NKV + _g, 0, 0}; \
            const bfloat128 _k0 = L(_a, kcache); _a[0] = 128; const bfloat128 _k1 = L(_a, kcache); _a[0] = 0; _a[1] = _pin + 1; \
            const bfloat128 _k2 = L(_a, kcache); _a[0] = 128; const bfloat128 _k3 = L(_a, kcache); _a[0] = 0; _a[1] = _pin + 2; \
            const bfloat128 _k4 = L(_a, kcache); _a[0] = 128; const bfloat128 _k5 = L(_a, kcache); _a[0] = 0; _a[1] = _pin + 3; \
            const bfloat128 _k6 = L(_a, kcache); _a[0] = 128; const bfloat128 _k7 = L(_a, kcache); \
            VROW(_v, _v0, _v1); _v[1] += 2; \
            VROW(_v, _v2, _v3); _v[1] += 2; \
            VROW(_v, _v4, _v5); _v[1] += 2; \
            VROW(_v, _v6, _v7); \
            int5 _o = {0, 4 * (rk_), OUT_BT(_g, t), 0, 0}, _w = {256 * _g, VPERM(4 * (rv_)), t, 0, 0}; \
            S(_o, kg, _k0); _o[0] = 128; S(_o, kg, _k1); _o[0] = 0; _o[1] += 1; S(_o, kg, _k2); _o[0] = 128; S(_o, kg, _k3); _o[0] = 0; _o[1] += 1; \
            S(_o, kg, _k4); _o[0] = 128; S(_o, kg, _k5); _o[0] = 0; _o[1] += 1; S(_o, kg, _k6); _o[0] = 128; S(_o, kg, _k7); \
            S(_w, vg, _v0); _w[0] += 128; S(_w, vg, _v1); _w[0] -= 128; _w[1] += 2; S(_w, vg, _v2); _w[0] += 128; S(_w, vg, _v3); _w[0] -= 128; _w[1] += 2; \
            S(_w, vg, _v4); _w[0] += 128; S(_w, vg, _v5); _w[0] -= 128; _w[1] += 2; S(_w, vg, _v6); _w[0] += 128; S(_w, vg, _v7); } } \
        else ONCE for (int _k = 0; _k < 4; ++_k) ONCE for (int _g = 0; _g < NKV; ++_g) { int5 _a = {0, _pin + _k, _ch * NKV + _g, 0, 0}, _o = {0, 4 * (rk_) + _k, OUT_BT(_g, t), 0, 0}; \
            bfloat128 _x0 = none, _x1 = none; if (_k < ntail) { _x0 = L(_a, kcache); _a[0] = 128; _x1 = L(_a, kcache); } \
            S(_o, kg, _x0); _o[0] = 128; S(_o, kg, _x1); \
            if (_k < ntail) { _a[0] = 0; _a[1] = VPERM(_pin + _k); VROW(_a, _y0, _y1); _x0 = _y0; _x1 = _y1; \
                int5 _w = {256 * _g, VPERM(4 * (rv_) + _k), t, 0, 0}; S(_w, vg, _x0); _w[0] += 128; S(_w, vg, _x1); } } } while (0)
void main(tensor qb, tensor kcache, tensor vcache, tensor qbm, tensor ranks, tensor cursor, tensor q2, tensor kg, tensor vg, tensor map,
          int T, int coff, int nblk, int NS, int lc, int until)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int NKV = 2;
    const int GQ = get_dim_size(q2, 1), LINES = (until + 4095) >> 12;   // (32 words of 128 positions a line)
    const short128 quiet = 0x7fc0;
    const bfloat128 none = *(const bfloat128*)&quiet;
    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        ONCE for (int l = 0; 2 * l < LINES; ++l) { ASK(l, ranks) ASK(l, qbm) }
        const int p = cur + t, nb = (p + 1) >> 2, ntail = p + 1 - 4 * nb, dense = nb <= nblk;
        const int blocks = (dense ? nb : nblk) + (ntail > 0), nw = (p >> 7) + 1, RB = (blocks + NS - 1) / NS;
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            if (s == 0)   // q of this row: GQ heads of every group, rows hl*T + t of batch g -> {., hl, 2 t + g}
                ONCE for (int g = 0; g < NKV; ++g) ONCE for (int h = 0; h < GQ; ++h) {
                    int5 a = {0, h * T + t, g, 0, 0}, o = {0, h, OUT_BT(g, t), 0, 0};
                    bfloat128 x0 = v_bf16_ld_tnsr_b(a, qb); a[0] = 128; bfloat128 x1 = v_bf16_ld_tnsr_b(a, qb);
                    v_bf16_st_tnsr(o, q2, x0); o[0] = 128; v_bf16_st_tnsr(o, q2, x1);
                }
            const int b0 = s * RB, b1 = b0 + RB;
            if (b0 >= blocks) continue;
            // the last word whose blocks before it are at most b0, or the one in front of it
            int lo = 0;
            unsigned at;
            if (dense) { lo = b0 >> 5; at = (unsigned)lo * (32u + (16u << 16)); }
            else {
                ONCE for (int st = nw > 512 ? 512 : 32; st >= 2; st >>= 4) {
                    int n = 0;
                    unsigned r[16];
#pragma unroll
                    for (int u = 0; u < 16; ++u) { const int o = lo + u * st; r[u] = LOADW(o < nw ? o : nw - 1, ranks); }
#pragma unroll
                    for (int u = 0; u < 16; ++u) n += (lo + u * st < nw && (int)(r[u] & 0xFFFFu) <= b0);
                    lo += (n - 1) * st;
                }
                at = LOADW(lo, ranks);
            }
            int rank = (int)(at & 0xFFFFu);
            // (one place that copies, for both kinds of rows: a kernel of more than 32 KiB takes twice as long to fetch, at every launch)
            const int near = p < until;
            int cnt = (int)(at >> 16), groups = 0;
            if (near) {
                const unsigned last = WORD(nw - 1);
                groups = (dense ? 16 * (nw - 1) : (int)(LOADW(nw - 1, ranks) >> 16)) + ONES(PAIRS(last));
                if (s == 0) { int5 ec = {40, 9, t, 0, 0}; s_i32_st_g(gen_addr(ec, map), groups); }
            }
            // (the words a slice reads lie together: the lines of twice an even share of them are asked for at once)
            if (!dense && nw > 32 * LINES) ONCE for (int l = lo >> 6, e = s_i32_min(nw - 1, lo + 2 * nw / NS) >> 6; l <= e; ++l) ASK(l, qbm)
            ONCE for (; rank < b1 && lo < nw; ++lo) {
                const unsigned x = WORD(lo);
                unsigned m = near ? PAIRS(x) : x;
                const int pc = ONES(x);
                if (rank + pc <= b0) { rank += pc; cnt += ONES(m); continue; }
                while (m != 0 && rank < b1) {
                    const int i = (int)s_u32_find_first(m, SW_FIND_ONE | SW_LSB);
                    m = m & (m - 1u);
                    const int low = near ? (int)((x >> i) & 1u) : 1, high = near ? (int)((x >> (i + 16)) & 1u) : 0, first = rank, two = groups + first - cnt;
                    const int b = 32 * lo + i, both = low & high;
                    int rk = first, rv = first;
                    rank += low + high;
                    if (first >= b0) {
                        if (near) {
                            rk = cnt;
                            rv = 32 * (cnt >> 4) + (cnt & 15);
                            int5 mc = {cnt & 63, cnt >> 6, t, 0, 0};
                            s_i32_st_g(gen_addr(mc, map), both ? PLACE(cnt, two) : low ? 0 : 8);
                            if ((cnt & 15) == 0) { mc[0] = cnt >> 4; mc[1] = 9; s_i32_st_g(gen_addr(mc, map), two - groups); }
                        }
                        ONCE for (int n = 0; n <= both; ++n) {
                            const int up = 16 * (n | (low ^ 1));
                            EMIT(b + up, n ? two : rk, rv + up);
                        }
                    }
                    ++cnt;
                }
            }
        }
    }
}
