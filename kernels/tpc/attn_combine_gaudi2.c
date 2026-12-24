#include "attn_shape.h"   // ATT_DH: 256 (default) or 128 (gaudium_attn128_combine: two f32 vectors per row)
// gaudium_attn_combine: merge the per-chunk partial outputs of the chunked attention core (gaudium_attn_softmax_chunk + PV GEMM).
//  in0 ao_part f32 {256, R, B}  unnormalised partial outputs, B = G*nch, CHUNK-MAJOR b = ch*G + g (G = 4 kv groups)
//  in1 stats   f32 {64, 2, R, B}  per (row, chunk) max m and sum s, 64 equal lanes each
//  -DFRESH build: in2 ao_f f32 {256, R, G}, in3 stats_f f32 {64, 2, R, G}: one more "chunk" per group, the fresh window of a
//      chained MTP pass (gaudium_attn_softmax_fresh + its PV GEMM), merged with the same weights.
//  out0 ao f32 {256, R, G}: ao[:, r, g] = sum_ch w_ch ao_part[:, r, ch*G+g] / sum_ch w_ch s_ch,   w_ch = exp(m_ch - max_ch m_ch)
//  Channel order as stored by the PV GEMM (the V cache's lane order: attn_post_f32 reads it directly). nch = 1 is the plain 1/s normalisation.
//  index space 2-D: dim0 = R, dim1 = G.   scalars: nch
//  -DUNROLL (node param 1 = 1) overlaps independent chunks, preserving their accumulation order.
//  -DROW_PAIR with -DUNROLL (prefill, param 1 = 2) also overlaps adjacent rows; an odd final row uses the one-row loop.
//  -DCSTAT build (the stats of gaudium_attn_softmax16pc, same tensor shape): one vector holds a statistic of the 64 rows of a block
//      R0 .. R0 + 63 (R0 a multiple of 64), lane j = row R0 + j:
//        stats[j][0][R0][b] = m,  stats[j][1][R0][b] = s (lane 0 of the replicated format),
//        stats[j][0][R0 + 1][b] = s as lanes 16 .. 31 and 48 .. 63 of the replicated format hold it: the softmax's lane reduction adds the
//        four 16-lane groups in another order there, so that value may differ from the first in its last bit.
//      The other rows of dim 2 are neither written nor read. 259 vectors per (64 rows, chunk) are read instead of 448.
//      M, the weights and both sums are computed for 64 rows at once; the weights wait in VLM, one vector per chunk, and the partial
//      outputs of two adjacent rows are summed per pass over the chunks (four rows for nch <= 3). Every lane sees the operations of the
//      plain build in their order.
//      Any partition is allowed: a 64-row block that a box cuts is read by both of its boxes. R % 64 = 1 is not supported: the last block
//      would have no row R0 + 1 for its third vector.
// Decode exp: the vendor v_exp_f32 is off by a factor of ~2 at exactly 42 inputs in [-104, 0]
// (one per odd k in -121..-1, x log2 e just below k; x = -0.693147182 gives 1.0; exhaustive card scan == libtpcsim). DEXP is the
// FASTEXP formula of the prefill build (EXPD below: max 1 ulp on [-87, 0], none of those errors, 13 VPU ops instead of 29);
// Every build (plain, -DFRESH, the -DUNROLL prefill build: still bit-identical to the plain one); -DVENDOR_EXP restores v_exp_f32 (A/B builds).
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#if defined(OCTAVES)
// -DOCTAVES: m counts whole octaves (attn_softmax8), so a weight is 2^(m - M), exact, and 0 from 127 octaves down.
#define DEXP(x) ({ int64 _n = v_convert_f32_to_i32_b(v_f32_max_b((x), -127.f), SW_RHNE); (float64)(v_i32_shl_b(_n, 23) + 0x3f800000); })
#elif defined(VENDOR_EXP)
#define DEXP(x) v_exp_f32(x)
#else
#define DEXP(x) EXPD(x)
#endif
#ifdef K8V4
#include "wh256.h"
#endif
#ifdef CSTAT
#if ATT_DH != 256 || defined(FRESH) || defined(K8V4)
#error "CSTAT: 256 channels, no fresh window, no K8V4"
#endif
// v_reciprocal_f32 uses the function tables, which leave 16 KiB of VLM: exactly the weights of 64 chunks, so nothing else may live there.
#ifndef CS_NW
#define CS_NW 64
#endif
__local__ float64 W[CS_NW];
#define CS_WRA MkWrA(0b11, 0b11, 0b11, 0b11)
// Row order -> pass order. Row j = 16 s + 4 t + d of the block moves from lane 4 t + d of 16-lane group s to group d, so that four adjacent
// rows sit at one place of the four groups: CS_A puts it at lane 8 (t >> 1) + 2 (d ^ s) + (t & 1) of group s, the moves bring lane pair q
// of group d ^ q to group d. (SHUFFLE picks the 8-lane half per source index, not per destination lane: each half keeps its own lanes.)
#define CS_PERM(x_) ({ const float64 _x = v_f32_shuffle_b((x_), CS_A, 0, (x_)); \
    float64 _y = v_f32_mov_dual_group_all_b(_x, 0x0000FF00, 1, 0, 3, 2, CS_WRA, _x); \
    _y = v_f32_mov_dual_group_all_b(_x, 0x00FF0000, 2, 3, 0, 1, CS_WRA, _y); \
    v_f32_mov_dual_group_all_b(_x, 0xFF000000, 3, 2, 1, 0, CS_WRA, _y); })
#define CS_GROUP(x_, d_) v_f32_mov_dual_group_all_b((x_), 0xFFFFFFFF, (d_), (d_), (d_), (d_), CS_WRA, (x_))
#define CS_STR(x_) #x_
#define CS_PAT(src_) ((((src_) & 7) | (((src_) >> 3) << 5)) | 0x80)
#endif
#ifdef FRESH
void main(tensor ao_part, tensor stats, tensor ao_f, tensor stats_f, tensor ao, int nch)
#elif defined(ACCUM)
// -DACCUM: online group fold (no 1/S divide). Folds `nch` pages from ao_part/stats into running
// (ao_acc, stats_acc). With first == 1 overwrites; with first == 0 rescales and merges prior state.
void main(tensor ao_part, tensor stats, tensor ao_acc, tensor stats_acc, int nch, int first)
#elif defined(DYNCH)
// -DDYNCH: the chunk count comes from the tile's cursor in device memory: nch = ceil((cursor + rows) / 2^shift), the chunks
// that hold a key some row of the tile sees, capped to the chunks the tensors hold. One program serves every tile position.
#ifdef DTAIL
void main(tensor ao_part, tensor stats, tensor cursor, tensor ao, int rows, int shift, int limit)
#else
void main(tensor ao_part, tensor stats, tensor cursor, tensor ao, int rows, int shift)
#endif
#else
void main(tensor ao_part, tensor stats, tensor ao, int nch)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
#ifdef ACCUM
    const int G = get_dim_size(ao_acc, 2);
#else
    const int G = get_dim_size(ao, 2);
#endif
#ifdef DYNCH
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
    const int cap = get_dim_size(ao_part, 2) / G;
    int nch = (cur + rows + (1 << shift) - 1) >> shift;
    nch = nch < 1 ? 1 : (nch > cap ? cap : nch);
#endif
#ifdef DTAIL
#if !defined(DYNCH) || !defined(CSTAT)
#error "-DDTAIL needs -DDYNCH -DCSTAT"
#endif
    // -DDTAIL: a tile that starts fewer than `limit` keys into its last chunk (its diagonal page) had that chunk computed apart
    // and stored in the tensors' last chunk slot, which no other page of any tile uses. The other chunks are read in place, then
    // that one from there: the loops over chunks stop one short and one more step follows each. Every operation and its order
    // is that of the plain build. The unrolled passes are built twice, so a tile without a staged chunk runs the plain code.
    const bool tail = (cur & ((1 << shift) - 1)) < limit && nch < cap;
    const int nr = tail ? nch - 1 : nch, tail_at = cap - 1;
#define CS_NR nr
#define CS_T tail
#else
#define CS_NR nch
#define CS_T 0
#endif
    const float NEG = -1e30f;
#ifdef K8V4
    WH_INIT_TABLES(WP1, WP2, WP4, WP8, WS1, WS2, WS4, WS8, WS16, WS32, WD0, WD1, WD2, WD3);
    const uchar256 _wh_l8 = _wh_l16 & 7;
    const uchar256 _wh_grp = _wh_l16 & 8;
    const uchar256 PAT_GDEINT = wh_shuf_enc(_wh_grp | ((_wh_l8 & 3) << 1) | (_wh_l8 >> 2));
    const uchar256 PAT_GINTER = wh_shuf_enc(_wh_grp | (_wh_l8 >> 1) | ((_wh_l8 & 1) << 2));
    const int64 SEL_A = v_i32_and_b(v_i32_xor_b(v_i32_shr_b(_wh_ln, 2), v_i32_shr_b(_wh_ln, 3)), 1);
#define K8V4_INV_STORE(row_, g_, v0_, v1_, v2_, v3_) do { \
    float64 _r0, _r1, _r2, _r3, _w0, _w1, _w2, _w3; \
    WH_DEINTERLEAVE_PAIR((v0_), (v1_), _r0, _r1, PAT_GDEINT, WP4, WP8, SEL_A); \
    WH_DEINTERLEAVE_PAIR((v2_), (v3_), _r2, _r3, PAT_GDEINT, WP4, WP8, SEL_A); \
    WH_INV256(_r0, _r1, _r2, _r3, WP1, WP2, WP4, WP8, WS1, WS2, WS4, WS8, WS16, WS32, WD0, WD1, WD2, WD3); \
    WH_INTERLEAVE_PAIR(_r0, _r1, _w0, _w1, PAT_GINTER, WP4, WP8, SEL_A); \
    WH_INTERLEAVE_PAIR(_r2, _r3, _w2, _w3, PAT_GINTER, WP4, WP8, SEL_A); \
    int5 _oc = {0, (row_), (g_), 0, 0}; \
    v_f32_st_tnsr(_oc, ao, _w0); _oc[0] = 64; \
    v_f32_st_tnsr(_oc, ao, _w1); _oc[0] = 128; \
    v_f32_st_tnsr(_oc, ao, _w2); _oc[0] = 192; \
    v_f32_st_tnsr(_oc, ao, _w3); \
} while (0)
#endif
#ifdef CSTAT
#ifndef CS_UNROLL
#define CS_UNROLL 4
#endif
#ifndef CS_MX   // of the four product pairs and the four sum pairs of two rows, how many use the x2 form
#define CS_MX 1
#endif
#ifndef CS_AX
#define CS_AX 3
#endif
    const int r0 = idx[0], r1 = idx[0] + isz[0];
    for (int g = idx[1]; g < idx[1] + isz[1]; ++g) {
        for (int R0 = r0 & ~63; R0 < r1; R0 += 64) {
            // the pattern of CS_PERM; the term R0 >> 30 (0) keeps it out of the registers of the passes below
            const uchar256 lid8 = read_lane_id_1b_b() ^ (unsigned char)(R0 >> 30);
            const uchar256 ln = (lid8 >> 2) & 15, dg = lid8 >> 6;
            const uchar256 CS_A = CS_PAT((ln & 8) | ((ln & 1) << 2) | (((ln >> 1) & 3) ^ dg)), dg2 = dg << 1;
            float64 M = NEG;
#pragma unroll 4
            for (int ch = 0; ch < CS_NR; ++ch) {
                int5 sc = {0, 0, R0, ch * G + g, 0};
                const float64 m = v_f32_ld_tnsr_b(sc, stats);
                W[ch] = m;
                M = v_f32_max_b(M, m);
            }
#ifdef DTAIL
            if (tail) {
                int5 sc = {0, 0, R0, tail_at * G + g, 0};
                const float64 m = v_f32_ld_tnsr_b(sc, stats);
                W[nr] = m;
                M = v_f32_max_b(M, m);
            }
#endif
            // the weights w = exp(m - M) and the two sums of w s, in chunk order; four chunks at a time, VLM reads before the VLM writes
            float64 Se = 0.f, So = 0.f;
#define CS_SUM(S_, w_, k_, r_, ch_) { int5 sc = {0, (k_), (r_), (ch_) * G + g, 0}; S_ = v_f32_add_b(S_, v_f32_mul_b(w_, v_f32_ld_tnsr_b(sc, stats))); }
            int c4 = 0;
            for (; c4 + 3 < CS_NR; c4 += 4) {
                const float64 x0 = W[c4], x1 = W[c4 + 1], x2 = W[c4 + 2], x3 = W[c4 + 3];
                const float64 w0 = DEXP(x0 - M), w1 = DEXP(x1 - M), w2 = DEXP(x2 - M), w3 = DEXP(x3 - M);
                CS_SUM(Se, w0, 1, R0, c4) CS_SUM(Se, w1, 1, R0, c4 + 1) CS_SUM(Se, w2, 1, R0, c4 + 2) CS_SUM(Se, w3, 1, R0, c4 + 3)
                CS_SUM(So, w0, 0, R0 + 1, c4) CS_SUM(So, w1, 0, R0 + 1, c4 + 1) CS_SUM(So, w2, 0, R0 + 1, c4 + 2) CS_SUM(So, w3, 0, R0 + 1, c4 + 3)
                const float64 p0 = CS_PERM(w0), p1 = CS_PERM(w1), p2 = CS_PERM(w2), p3 = CS_PERM(w3);
                W[c4] = p0; W[c4 + 1] = p1; W[c4 + 2] = p2; W[c4 + 3] = p3;
            }
            for (; c4 < CS_NR; ++c4) {
                const float64 w0 = DEXP(W[c4] - M);
                CS_SUM(Se, w0, 1, R0, c4) CS_SUM(So, w0, 0, R0 + 1, c4)
                W[c4] = CS_PERM(w0);
            }
#ifdef DTAIL
            if (tail) {
                const float64 w0 = DEXP(W[nr] - M);
                CS_SUM(Se, w0, 1, R0, tail_at) CS_SUM(So, w0, 0, R0 + 1, tail_at)
                W[nr] = CS_PERM(w0);
            }
#endif
            const float64 ie = v_reciprocal_f32(Se), io = v_reciprocal_f32(So);
            const float64 Ie = CS_PERM(ie), Io = CS_PERM(io);
            // `at` is the lane of group 0 that CS_PERM gave to rows ra .. ra + 3 (lane at ^ 2 d of group d holds row ra + d)
#define CS_AT const int ra = R0 + (((at >> 1) & 3) << 4) + (at & 8) + ((at & 1) << 2); const uchar256 pat = dg2 ^ (unsigned char)CS_PAT(at);
#define CS_LOAD(p_, q_, r_) { int5 ac = {0, (r_), b, 0, 0}; p_.v1 = v_f32_ld_tnsr_b(ac, ao_part); ac[0] = 64; p_.v2 = v_f32_ld_tnsr_b(ac, ao_part); \
                    ac[0] = 128; q_.v1 = v_f32_ld_tnsr_b(ac, ao_part); ac[0] = 192; q_.v2 = v_f32_ld_tnsr_b(ac, ao_part); }
            // a = a + w p, two roundings. The x2 operations take two vectors at once but close the load slot: mx_ / ax_ choose them per use.
#define CS_ADD(mx_, ax_, a_, p_, w_) { float128 _m; \
                    if (mx_) _m = v_f32_mul_x2_b(p_, w_, w_); else { _m.v1 = v_f32_mul_b(p_.v1, w_); _m.v2 = v_f32_mul_b(p_.v2, w_); } \
                    if (ax_) a_ = v_f32_add_x2_b(a_, _m.v1, _m.v2); else { a_.v1 = v_f32_add_b(a_.v1, _m.v1); a_.v2 = v_f32_add_b(a_.v2, _m.v2); } }
            // 1 / s of row ra + d_: groups 0, 2 from the even value, groups 1, 3 from the odd one
#define CS_INV(d_) v_f32_mov_dual_group_all_b(yo, 0xFFFFFFFF, d_, d_, d_, d_, MkWrA(0, 0b11, 0, 0b11), CS_GROUP(ye, d_))
#define CS_STORE(p_, q_, r_, in_) { int5 tc = {0, (r_), g, 0, 0}; v_f32_st_tnsr(tc, ao, p_.v1, 0, in_, 0); tc[0] = 64; v_f32_st_tnsr(tc, ao, p_.v2, 0, in_, 0); \
                    tc[0] = 128; v_f32_st_tnsr(tc, ao, q_.v1, 0, in_, 0); tc[0] = 192; v_f32_st_tnsr(tc, ao, q_.v2, 0, in_, 0); }
            // chunk ch_ of the two rows of a pass, with their weights
#define CS_CHUNK(ch_, ca_, cb_, wa_, wb_) CS_CHUNKB((ch_) * G + g, ca_, cb_, wa_, wb_)
#define CS_CHUNKB(b_, ca_, cb_, wa_, wb_) { const int b = (b_); float128 pa, qa, pb, qb; CS_LOAD(pa, qa, ca_) CS_LOAD(pb, qb, cb_) \
                    CS_ADD(0 < CS_MX, 0 < CS_AX, a0, pa, wa_) CS_ADD(1 < CS_MX, 1 < CS_AX, a1, qa, wa_) \
                    CS_ADD(2 < CS_MX, 2 < CS_AX, b0, pb, wb_) CS_ADD(3 < CS_MX, 3 < CS_AX, b1, qb, wb_) }
#ifdef DTAIL
            // the staged last chunk, at the coordinate no page of any tile uses
#define CS_TB (tail_at * G + g)
            // chunk ch_ of a fixed count n_: the last one may be staged
#define CS_SB(ch_, n_) (tail && (ch_) == (n_) - 1 ? CS_TB : (ch_) * G + g)
#else
#define CS_TB 0
#define CS_SB(ch_, n_) ((ch_) * G + g)
#endif
            // four chunks from ch, the last at coordinate b3_; the weights of the next are read one step ahead
#define CS_FOUR(d_, ca_, cb_, b3_) { \
                const int nx = ch + 4 < 63 ? ch + 4 : 63; \
                const float64 x1 = W[ch + 1], x2 = W[ch + 2], x3 = W[ch + 3], xn = W[nx]; \
                const float64 y1 = v_f32_shuffle_b(x1, pat, 0, x1), y2 = v_f32_shuffle_b(x2, pat, 0, x2), y3 = v_f32_shuffle_b(x3, pat, 0, x3), yn = v_f32_shuffle_b(xn, pat, 0, xn); \
                CS_CHUNK(ch, ca_, cb_, wa, wb) \
                { const float64 ua = CS_GROUP(y1, d_), ub = CS_GROUP(y1, (d_) + 1); CS_CHUNK(ch + 1, ca_, cb_, ua, ub) } \
                { const float64 ua = CS_GROUP(y2, d_), ub = CS_GROUP(y2, (d_) + 1); CS_CHUNK(ch + 2, ca_, cb_, ua, ub) } \
                { const float64 ua = CS_GROUP(y3, d_), ub = CS_GROUP(y3, (d_) + 1); CS_CHUNKB(b3_, ca_, cb_, ua, ub) } \
                wa = CS_GROUP(yn, d_); wb = CS_GROUP(yn, (d_) + 1); }
            // one pass over the chunks for rows ra + d_, ra + d_ + 1 at coordinates ca_, cb_: n_ in place, then if t_ the staged
            // one. The weights are read one step ahead. With t_ a constant 0 this is the plain pass; with 1, the staged chunk
            // closes the last group of four when three remain.
#define CS_PASS(un_, d_, ca_, cb_, ia_, ib_, n_, t_) { \
                float128 a0, a1, b0, b1; a0.v1 = 0.f; a0.v2 = 0.f; a1 = a0; b0 = a0; b1 = a0; \
                float64 wa, wb; { const float64 x = W[0], y = v_f32_shuffle_b(x, pat, 0, x); wa = CS_GROUP(y, d_); wb = CS_GROUP(y, (d_) + 1); } \
                int ch = 0; \
                if (un_ == 4) \
                    for (; ch + 3 < (n_); ch += 4) CS_FOUR(d_, ca_, cb_, (ch + 3) * G + g) \
                if ((t_) && un_ == 4 && ch + 3 == (n_)) CS_FOUR(d_, ca_, cb_, CS_TB) \
                else { \
                    for (; ch < (n_); ++ch) { \
                        const int nx = ch + 1 < 63 ? ch + 1 : 63; const float64 xn = W[nx], yn = v_f32_shuffle_b(xn, pat, 0, xn); \
                        CS_CHUNK(ch, ca_, cb_, wa, wb) \
                        wa = CS_GROUP(yn, d_); wb = CS_GROUP(yn, (d_) + 1); \
                    } \
                    if (t_) CS_CHUNKB(CS_TB, ca_, cb_, wa, wb) \
                } \
                const float64 ye = v_f32_shuffle_b(Ie, pat, 0, Ie), yo = v_f32_shuffle_b(Io, pat, 0, Io), va = CS_INV(d_), vb = CS_INV((d_) + 1); \
                a0 = v_f32_mul_x2_b(a0, va, va); a1 = v_f32_mul_x2_b(a1, va, va); b0 = v_f32_mul_x2_b(b0, vb, vb); b1 = v_f32_mul_x2_b(b1, vb, vb); \
                CS_STORE(a0, a1, ca_, ia_) CS_STORE(b0, b1, cb_, ib_) }
            // a fixed small number of chunks: four rows at once, no inner loop (x2_: bits 0, 2 the products, bits 1, 3 the sums that use x2)
#define CS_ROW4(n_, x2_, d_) { float128 a0, a1; a0.v1 = 0.f; a0.v2 = 0.f; a1 = a0; \
                _Pragma("unroll") \
                for (int ch = 0; ch < n_; ++ch) { \
                    const int b = CS_SB(ch, n_); const float64 w = CS_GROUP(y[ch], d_); \
                    float128 p, q; CS_LOAD(p, q, ra + (d_)) CS_ADD((x2_) & 1, (x2_) & 2, a0, p, w) CS_ADD((x2_) & 4, (x2_) & 8, a1, q, w) } \
                const float64 v = CS_INV(d_); a0 = v_f32_mul_x2_b(a0, v, v); a1 = v_f32_mul_x2_b(a1, v, v); CS_STORE(a0, a1, ra + (d_), 1) }
#define CS_SMALL(n_, x2_) for (int at = 0; at < 16; ++at) { CS_AT float64 y[n_]; \
                _Pragma("unroll") \
                for (int ch = 0; ch < n_; ++ch) { const float64 x = W[ch]; y[ch] = v_f32_shuffle_b(x, pat, 0, x); } \
                const float64 ye = v_f32_shuffle_b(Ie, pat, 0, Ie), yo = v_f32_shuffle_b(Io, pat, 0, Io); \
                CS_ROW4(n_, x2_, 0) CS_ROW4(n_, x2_, 1) CS_ROW4(n_, x2_, 2) CS_ROW4(n_, x2_, 3) }
            if (R0 < r0 || R0 + 64 > r1) {   // a block that the box cuts: a row outside the box repeats one of the box and is not stored
                for (int at = 0; at < 16; ++at) {
                    CS_AT
#define CS_CLAMP(r_) ((r_) < r0 ? r0 : ((r_) < r1 ? (r_) : r1 - 1))
#define CS_IN(r_) ((r_) >= r0 && (r_) < r1)
                    if (ra + 3 < r0 || ra >= r1) continue;
                    CS_PASS(1, 0, CS_CLAMP(ra), CS_CLAMP(ra + 1), CS_IN(ra), CS_IN(ra + 1), CS_NR, CS_T)
                    CS_PASS(1, 2, CS_CLAMP(ra + 2), CS_CLAMP(ra + 3), CS_IN(ra + 2), CS_IN(ra + 3), CS_NR, CS_T)
                }
            } else if (nch == 1) { CS_SMALL(1, 7) }
            else if (nch == 2) { CS_SMALL(2, 13) }
            else if (nch == 3) { CS_SMALL(3, 5) }
            else
#ifdef DTAIL
            if (tail)
                for (int at = 0; at < 16; ++at) {
                    CS_AT
                    CS_PASS(CS_UNROLL, 0, ra, ra + 1, 1, 1, nr, 1)
                    CS_PASS(CS_UNROLL, 2, ra + 2, ra + 3, 1, 1, nr, 1)
                }
            else
#endif
                for (int at = 0; at < 16; ++at) {
                    CS_AT
                    CS_PASS(CS_UNROLL, 0, ra, ra + 1, 1, 1, nch, 0)
                    CS_PASS(CS_UNROLL, 2, ra + 2, ra + 3, 1, 1, nch, 0)
                }
        }
    }
#else
#ifdef VPAIR
#define AC_OFF ((g & 1) * 128)
#else
#define AC_OFF 0
#endif
    for (int g = idx[1]; g < idx[1] + isz[1]; ++g) {
#ifdef ROW_PAIR
        int row = idx[0];
        const int end = row + isz[0];
        // Traverse the chunks once per pair. The two independent rows keep
        // separate accumulators and preserve the chunk order of the one-row tail.
        for (; row + 1 < end; row += 2) {
            float64 maxima[2] = {NEG, NEG};
#ifdef ACCUM
            if (!first) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int5 sc = {0, 0, row + r, g, 0};
                    maxima[r] = v_f32_max_b(maxima[r], v_f32_ld_tnsr_b(sc, stats_acc));
                }
            }
#endif
#pragma unroll 4
            for (int ch = 0; ch < nch; ++ch) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int5 sc = {0, 0, row + r, ch * G + g, 0};
                    maxima[r] = v_f32_max_b(maxima[r], v_f32_ld_tnsr_b(sc, stats));
                }
            }

            float64 sums[2] = {0};
            float64 partial[2][ATT_DH / 64] = {{0}};
#ifdef ACCUM
            if (!first) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int5 sc = {0, 0, row + r, g, 0};
                    float64 m = v_f32_ld_tnsr_b(sc, stats_acc);
                    sc[1] = 1;
                    float64 w = DEXP(m - maxima[r]);
                    sums[r] = w * v_f32_ld_tnsr_b(sc, stats_acc);
#pragma unroll
                    for (int v = 0; v < ATT_DH / 64; ++v) {
                        int5 ac = {v * 64, row + r, g, 0, 0};
                        partial[r][v] = w * v_f32_ld_tnsr_b(ac, ao_acc);
                    }
                }
            }
#endif
#pragma unroll 2
            for (int ch = 0; ch < nch; ++ch) {
                const int b = ch * G + g;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int5 sc = {0, 0, row + r, b, 0};
                    float64 m = v_f32_ld_tnsr_b(sc, stats);
                    sc[1] = 1;
                    float64 w = DEXP(m - maxima[r]);
                    sums[r] = sums[r] + w * v_f32_ld_tnsr_b(sc, stats);
#pragma unroll
                    for (int v = 0; v < ATT_DH / 64; ++v) {
                        int5 ac = {AC_OFF + v * 64, row + r, b, 0, 0};
                        partial[r][v] = partial[r][v] + w * v_f32_ld_tnsr_b(ac, ao_part);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#ifdef ACCUM
                int5 sc = {0, 0, row + r, g, 0};
                v_f32_st_tnsr(sc, stats_acc, maxima[r]);
                sc[1] = 1;
                v_f32_st_tnsr(sc, stats_acc, sums[r]);
#pragma unroll
                for (int v = 0; v < ATT_DH / 64; ++v) {
                    int5 oc = {v * 64, row + r, g, 0, 0};
                    v_f32_st_tnsr(oc, ao_acc, partial[r][v]);
                }
#else
                float64 inv = v_reciprocal_f32(sums[r]);
#ifdef K8V4
                K8V4_INV_STORE(row + r, g, partial[r][0] * inv, partial[r][1] * inv, partial[r][2] * inv, partial[r][3] * inv);
#else
#pragma unroll
                for (int v = 0; v < ATT_DH / 64; ++v) {
                    int5 oc = {v * 64, row + r, g, 0, 0};
                    v_f32_st_tnsr(oc, ao, partial[r][v] * inv);
                }
#endif
#endif
            }
        }
        for (; row < end; ++row) {
#else
        for (int row = idx[0]; row < idx[0] + isz[0]; ++row) {
#endif
            float64 M = NEG;
#ifdef ACCUM
            if (!first) {
                int5 sc = {0, 0, row, g, 0};
                M = v_f32_max_b(M, v_f32_ld_tnsr_b(sc, stats_acc));
            }
#endif
#ifdef UNROLL
#pragma unroll 4
#endif
            for (int ch = 0; ch < nch; ++ch) { int5 sc = {0, 0, row, ch * G + g, 0}; M = v_f32_max_b(M, v_f32_ld_tnsr_b(sc, stats)); }
#ifdef FRESH
            { int5 sc = {0, 0, row, g, 0}; M = v_f32_max_b(M, v_f32_ld_tnsr_b(sc, stats_f)); }
#endif
            float64 S = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#ifdef ACCUM
            if (!first) {
                int5 sc = {0, 0, row, g, 0};
                float64 m = v_f32_ld_tnsr_b(sc, stats_acc); sc[1] = 1; float64 s = v_f32_ld_tnsr_b(sc, stats_acc);
                float64 w = DEXP(m - M);
                S = w * s;
                int5 ac = {0, row, g, 0, 0};
                o0 = w * v_f32_ld_tnsr_b(ac, ao_acc); ac[0] = 64;
                o1 = w * v_f32_ld_tnsr_b(ac, ao_acc);
#if ATT_DH == 256
                ac[0] = 128; o2 = w * v_f32_ld_tnsr_b(ac, ao_acc); ac[0] = 192;
                o3 = w * v_f32_ld_tnsr_b(ac, ao_acc);
#endif
            }
#endif
#ifdef UNROLL
#pragma unroll 4
#endif
            for (int ch = 0; ch < nch; ++ch) {
                const int b = ch * G + g;
                int5 sc = {0, 0, row, b, 0};
                float64 m = v_f32_ld_tnsr_b(sc, stats); sc[1] = 1; float64 s = v_f32_ld_tnsr_b(sc, stats);
                float64 w = DEXP(m - M);
                S = S + w * s;
                int5 ac = {AC_OFF, row, b, 0, 0};
                o0 = o0 + w * v_f32_ld_tnsr_b(ac, ao_part); ac[0] = AC_OFF + 64;
                o1 = o1 + w * v_f32_ld_tnsr_b(ac, ao_part);
#if ATT_DH == 256
                ac[0] = AC_OFF + 128; o2 = o2 + w * v_f32_ld_tnsr_b(ac, ao_part); ac[0] = AC_OFF + 192;
                o3 = o3 + w * v_f32_ld_tnsr_b(ac, ao_part);
#endif
            }
#ifdef FRESH
            {
                int5 sc = {0, 0, row, g, 0};
                float64 m = v_f32_ld_tnsr_b(sc, stats_f); sc[1] = 1; float64 s = v_f32_ld_tnsr_b(sc, stats_f);
                float64 w = DEXP(m - M);
                S = S + w * s;
                int5 ac = {0, row, g, 0, 0};
                o0 = o0 + w * v_f32_ld_tnsr_b(ac, ao_f); ac[0] = 64;
                o1 = o1 + w * v_f32_ld_tnsr_b(ac, ao_f);
#if ATT_DH == 256
                ac[0] = 128; o2 = o2 + w * v_f32_ld_tnsr_b(ac, ao_f); ac[0] = 192;
                o3 = o3 + w * v_f32_ld_tnsr_b(ac, ao_f);
#endif
            }
#endif
#ifdef ACCUM
            int5 sc = {0, 0, row, g, 0};
            v_f32_st_tnsr(sc, stats_acc, M);
            sc[1] = 1;
            v_f32_st_tnsr(sc, stats_acc, S);
            int5 oc = {0, row, g, 0, 0};
            v_f32_st_tnsr(oc, ao_acc, o0); oc[0] = 64;
            v_f32_st_tnsr(oc, ao_acc, o1);
#if ATT_DH == 256
            oc[0] = 128; v_f32_st_tnsr(oc, ao_acc, o2); oc[0] = 192;
            v_f32_st_tnsr(oc, ao_acc, o3);
#else
            (void)o2; (void)o3;
#endif
#else
            float64 inv = v_reciprocal_f32(S);
#ifdef K8V4
            K8V4_INV_STORE(row, g, o0 * inv, o1 * inv, o2 * inv, o3 * inv);
#else
            int5 oc = {0, row, g, 0, 0};
            v_f32_st_tnsr(oc, ao, o0 * inv); oc[0] = 64;
            v_f32_st_tnsr(oc, ao, o1 * inv);
#if ATT_DH == 256
            oc[0] = 128; v_f32_st_tnsr(oc, ao, o2 * inv); oc[0] = 192;
            v_f32_st_tnsr(oc, ao, o3 * inv);
#else
            (void)o2; (void)o3;
#endif
#endif
#endif
        }
    }
#endif
}
