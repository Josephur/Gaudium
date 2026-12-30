// gaudium_ik_softmax: the masked softmax numerator of an Inkling 2 attention layer over its K / V ring or its chunked cache, with the
// layer's relative-position bias:
//   x[key] = scores[key] * scale + bias[head, pos - keypos]        the bias is zero beyond the bias extent (1024 positions back)
//   P[key] = exp(x - m) at the keys the row sees, 0 elsewhere;  stats = (m, sum of the exp)
// The attention sink (one more logit per row and head with a zero value) and the normalisation are applied by gaudium_ik_combine.
//  in0 scores f32 {C, R, B}   B = G kv groups x nch chunks, chunk-major b = ch G + g;  R = GQ T rows per group, row = hl T + t
//  in1 bias   f32 {8 BW, (NH / 8) T}: row grp T + t, channels [BW h', BW (h' + 1)) = head 8 grp + h' of row t, REVERSED and padded:
//             channel BW h' + x holds the bias at distance d = BOFF - x (zero where d is outside [0, extent)); BW = BOFF + 65.
//             The 64 keys from key j0 on are at distances dd, dd - 1, .., so their biases are the 64 channels from BOFF - dd on:
//             one plain vector load, no lane reversal. (The loader builds the reversed, padded projection.)
//             -DHEADS: f32 {4 BW, (NH / 8) T, 2}: slice 0 the heads 0 .. 3 of a group, slice 1 the others, with no padding: BW = BOFF + 1 =
//             the extent. Lanes outside a head's window hold a neighbour's bias or none and are masked by their distance.
//  in2 cursor i32 {1}
//  out0 P bf16 {C, R, B}: interleaved inside each block of 128 keys (lane m <- key m even ? m / 2 : 64 + (m - 1) / 2), matched by the
//       value rows' order (VPERM)
//  out1 stats f32 {64, 2, R, B}: [lane][0] = m (the row's max over the chunk, 64 equal lanes), [lane][1] = the sum of the exp
//  ring == 1: one chunk of C = RING slots, slot = position & (RING - 1); a row at position p sees the W positions (p - W, p].
//             RING >= W + T - 1 and RING >= W + 64 keep the rows ahead of a row and the wrapped lanes outside its window.
//  ring == 0: chunk ch covers positions [ch C, ch C + C); a row at p sees every position up to p.
//  A chunk a row sees nothing of gets m = -1e30, s = 0, P = 0.
//  index space {R B}: point pp = b R + row;  -DHEADS (Direct): pp = (row G + g) nch + ch, so that equal runs of points hold whole
//  heads' rows with all their chunks, seen or not.   scalars: T, coff, W, ring, nch, GQ, BOFF, scale (f32 bits).
//  C <= 8192, a multiple of 256.
// Keys go in blocks of 256 from the oldest visible one on, and the sum of the exponentials is four sums over the blocks' quarters, so it
// depends on the row's position alone. The logits are kept in units of ln 2 / 512, so that their distance from the maximum, rounded to
// 16 bits, is the exponent (7 bits) and the fraction (9 bits) of the weight; the fraction's power of two is a quadratic in BF16. A key
// more than 64 ln 2 below the maximum weighs nothing.
#include "ik_common.h"
#include "attn_softmax16_coeffs.h"
#ifdef HEADS
#define HMASK 3
#define HSLICE(h_) (((h_) >> 2) & 1)
#else
#define HMASK 7
#define HSLICE(h_) 0
#endif
#define NEG (-1.0e30f)
#define UNITS 738.65986f         // 512 / ln 2
#define UNIT 0.0013538030870f
__local__ float64 XV[128];   // one row's masked logits; two rows' scores in the sweeps over whole chunks
#ifdef HEADS
// The sweeps over chunks that a row sees whole and that lie beyond the reach of the bias: two points at a time, and the scores and the
// maxima of the next two are taken in the sweep that weighs the present two, so that the reductions of four rows share one place and
// no chain of operations is waited for. The bits are those of the row-at-a-time path: a positive scale and its rounding keep the order,
// so the scaled maximum is the maximum of the scaled scores; the sums run over the same quarters in the same order.
#define WHOLE_KEYS 4096   // the longest chunk these sweeps take: two rows of scores fill XV
#define TAKE(c_, i_, m_) { const float64 _x = v_f32_ld_tnsr_b(c_, scores); c_[0] += 64; XV[i_] = _x; m_ = v_f32_max_b(m_, _x); }
#define TAKE_BLOCKS(ca_, cb_, k_) \
    TAKE(ca_, (k_), na0) TAKE(ca_, (k_) + 1, na1) TAKE(ca_, (k_) + 2, na0) TAKE(ca_, (k_) + 3, na1) \
    TAKE(cb_, (k_) + 4, nb0) TAKE(cb_, (k_) + 5, nb1) TAKE(cb_, (k_) + 6, nb0) TAKE(cb_, (k_) + 7, nb1)
#define HELD(t_, i_, mm_) { float128 _x; _x.v1 = XV[i_]; _x.v2 = XV[(i_) + 1]; \
    t_ = rounded(v_f32_add_x2_b(v_f32_mul_x2_b(_x, scale, scale), mm_, mm_)); }
#define HELD_BLOCKS(k_) HELD(t0, (k_), mma) HELD(t1, (k_) + 2, mma) HELD(t2, (k_) + 4, mmb) HELD(t3, (k_) + 6, mmb)
#define GIVE(t_, c_, s_) { const bfloat128 _e = power(t_); s_ = v_bf16_mac_acc32_b(_e, one, s_); v_bf16_st_tnsr(c_, P, _e); c_[0] += 128; }
#define GIVE_BLOCKS GIVE(t0, oa, sa0) GIVE(t1, oa, sa1) GIVE(t2, ob, sb0) GIVE(t3, ob, sb1)
#define TOP(m_, a0_, a1_) const float64 m_ = REDUCE_MAX64(v_f32_max_b(a0_, a1_), P8, P4, P2, P1) * scale;
#endif
// The distances d <= 0 of two vectors of keys as 16-bit numbers, and 2^(t / 512) of such: 0 from -32768 on.
static inline short128 rounded(const float128 d)
{
    const short128 t = v_convert_f32_to_i16_b(d.v1, 0, SW_RHNE, *(const short128*)&d.v1);   // the odd lanes come with the next one
    return v_convert_f32_to_i16_b(d.v2, 1, SW_RHNE, t);
}
static inline bfloat128 power(const short128 t)
{
    const bfloat128 f = v_convert_i16_to_bf16_b(v_i16_and_b(t, (short128)511), SW_RHNE);
    bfloat128 q = v_bf16_madd_b(f, (bfloat128)S16_Q2, (bfloat128)S16_Q1);
    q = v_bf16_madd_b(q, f, (bfloat128)1.0f);
    q = v_bf16_form_fp_num_ie_b((char256)v_i16_ash_b(t, (char256)-9), q, q, SW_ADD_BIAS);
    return v_bf16_sel_eq_i16_b(t, (short128)(short)-32768, (bfloat128)0.0f, q);
}
#define weights(d_) power(rounded(d_))

#ifdef KV8
void main(tensor scores, tensor bias, tensor cursor, tensor P, tensor stats,
          int T, int coff, int W, int ring, int nch, int GQ, int BOFF, int scale_bits, int pmul_bits)
#else
void main(tensor scores, tensor bias, tensor cursor, tensor P, tensor stats,
          int T, int coff, int W, int ring, int nch, int GQ, int BOFF, int scale_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    IK_PATS
    const int64 lane = (int64)read_lane_id_4b_b();
    const float scale = *(float*)&scale_bits * UNITS;
#ifdef KV8
    const float pmul = *(float*)&pmul_bits;
#endif
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int C = get_dim_size(scores, 0), RR = get_dim_size(scores, 1), B = get_dim_size(scores, 2), G = B / nch, M1 = C - 1, NB = C >> 8;
#ifdef HEADS
    const int BW = BOFF + 1;
#else
    const int BW = BOFF + 65;
#endif
    // The first point's place; the next ones count on from it.
#ifdef HEADS
    int ch = idx[0] % nch, g = idx[0] / nch % G, row = idx[0] / nch / G;
#else
    int row = idx[0] % RR, g = idx[0] / RR % G, ch = idx[0] / RR / G;
#endif
    int hl = row / T, t = row - hl * T;
#ifdef HEADS
    // TODO(rusty-bends-overhaul): the chunks before `whole` end more than BOFF positions before every row of the tile.
    const int whole = ring || C > WHOLE_KEYS ? 0 : s_i32_max(s_i32_min((cur - BOFF) / C, nch), 0);
    const bfloat128 one = 1.0f;
#define NEXT_POINT { if (++ch == nch) { ch = 0; if (++g == G) { g = 0; ++row; if (++t == T) { t = 0; ++hl; } } } }
    // The whole chunks of the box first, two points at a time. PICK: the point at hand, and on to the next whole one.
#define PICK(r_, b_) { r_ = row; b_ = ch * G + g; --todo; ++ch; const bool _g = ch >= whole; ch = _g ? 0 : ch; g += _g; \
    const bool _r = g >= G; g = _r ? 0 : g; row += _r; }
    if (whole > 0) {
        // TODO(rusty-bends-overhaul): `todo` points of the box have ch < whole, and PICK gives each of them once.
        const int end = idx[0] + isz[0], runs = end / nch;
        int todo = (runs - idx[0] / nch) * whole + s_i32_min(end - runs * nch, whole) - s_i32_min(ch, whole);
        if (ch >= whole) { ch = 0; if (++g == G) { g = 0; ++row; } }
        if (todo > 0) {
            // An odd one at the end is taken twice.
            int ra, ba;
            PICK(ra, ba)
            int rb = ra, bb = ba;
            if (todo > 0) PICK(rb, bb)
            float64 na0 = NEG, na1 = NEG, nb0 = NEG, nb1 = NEG;
            {
                int5 ca = {0, ra, ba, 0, 0}, cb = {0, rb, bb, 0, 0};
#pragma unroll 2
                for (int k = 0; k < NB; ++k) { TAKE_BLOCKS(ca, cb, 8 * k) }
            }
            TOP(ma, na0, na1) TOP(mb, nb0, nb1)
            float64 mra = ma, mrb = mb;
#pragma nounroll
            for (;;) {
                const bool last = todo <= 0;
                int qa = ra, ga = ba, qb = rb, gb = bb;
                if (!last) {
                    PICK(qa, ga)
                    qb = qa; gb = ga;
                    if (todo > 0) PICK(qb, gb)
                }
                const float64 mma = mra * -1.0f, mmb = mrb * -1.0f;
                float128 sa0, sa1, sb0, sb1;
                sa0.v1 = 0.f; sa0.v2 = 0.f; sa1 = sa0; sb0 = sa0; sb1 = sa0;
                na0 = NEG; na1 = NEG; nb0 = NEG; nb1 = NEG;
                int5 oa = {0, ra, ba, 0, 0}, ob = {0, rb, bb, 0, 0}, ca = {0, qa, ga, 0, 0}, cb = {0, qb, gb, 0, 0};
                // A block's distances are taken one round ahead of its weights, and its place then gets the scores of the next two rows.
                short128 t0, t1, t2, t3;
                HELD_BLOCKS(0)
#pragma nounroll
                for (int k = 8; k < 8 * NB; k += 8) {
                    TAKE_BLOCKS(ca, cb, k - 8)
                    GIVE_BLOCKS
                    HELD_BLOCKS(k)
                }
                TAKE_BLOCKS(ca, cb, 8 * NB - 8)
                GIVE_BLOCKS
                const float64 ta = REDUCE64((sa0.v1 + sa0.v2) + (sa1.v1 + sa1.v2), P8, P4, P2, P1);
                const float64 tb = REDUCE64((sb0.v1 + sb0.v2) + (sb1.v1 + sb1.v2), P8, P4, P2, P1);
                const float64 ua = mra * UNIT, ub = mrb * UNIT;
                TOP(va, na0, na1) TOP(vb, nb0, nb1)
                int5 a0 = {0, 0, ra, ba, 0}, a1 = {0, 1, ra, ba, 0}, b0 = {0, 0, rb, bb, 0}, b1 = {0, 1, rb, bb, 0};
                v_f32_st_tnsr(a0, stats, ua); v_f32_st_tnsr(a1, stats, ta); v_f32_st_tnsr(b0, stats, ub); v_f32_st_tnsr(b1, stats, tb);
                mra = va; mrb = vb; ra = qa; ba = ga; rb = qb; bb = gb;
                if (last) break;
            }
        }
        if (whole == nch) return;
        ch = idx[0] % nch; g = idx[0] / nch % G; row = idx[0] / nch / G; hl = row / T; t = row - hl * T;
    }
#endif
#pragma nounroll
    for (int left = isz[0]; left > 0; --left) {
#ifdef HEADS
        if (ch < whole) { NEXT_POINT continue; }
#endif
        const int b = ch * G + g, h = GQ * g + hl, brow = (h >> 3) * T + t, bbase = BW * (h & HMASK);
        const int p = cur + t;
        // first, seen: the first block that holds a key in view and the number of such blocks; dd: the distance of its first key from
        // the row; reach: the keys at distances 0 .. reach - 1 are in view; plain: the blocks at the front that lie whole in view and
        // before the reach of the bias
        int first = 0, dd, reach, plain = 0;
        if (ring) {
            reach = s_i32_min(p + 1, W);
            const int s = (p - reach + 1) & M1;
            first = s >> 8;
            dd = reach - 1 + (s & 255);
        } else {
            dd = p - ch * C;
            reach = dd + 1;
            plain = s_i32_max(s_i32_min((dd - BOFF) >> 8, NB), 0);
        }
        const int seen = dd < 0 ? 0 : s_i32_min((dd + 256) >> 8, NB);
        // TODO(rusty-bends-overhaul): the blocks (first + k) mod NB for k < NB are every block once; those from `seen` on hold no
        // visible key, and those before `plain` only visible ones that are more than BOFF positions back.
        float64 m = NEG, s = 0.f;
        if (seen > 0) {
            float128 ma, mb;
            ma.v1 = NEG; ma.v2 = NEG; mb = ma;
            int5 c = {0, row, b, 0, 0};
#pragma unroll 2
            for (int k = 0; k < plain; ++k) {
                float128 x, y;
                c[0] = k << 8;
                x.v1 = v_f32_ld_tnsr_b(c, scores); c[0] += 64;
                x.v2 = v_f32_ld_tnsr_b(c, scores); c[0] += 64;
                y.v1 = v_f32_ld_tnsr_b(c, scores); c[0] += 64;
                y.v2 = v_f32_ld_tnsr_b(c, scores);
                x = v_f32_mul_x2_b(x, scale, scale); y = v_f32_mul_x2_b(y, scale, scale);
                XV[4 * k] = x.v1; XV[4 * k + 1] = x.v2; XV[4 * k + 2] = y.v1; XV[4 * k + 3] = y.v2;
                ma.v1 = v_f32_max_b(ma.v1, x.v1); ma.v2 = v_f32_max_b(ma.v2, x.v2);
                mb.v1 = v_f32_max_b(mb.v1, y.v1); mb.v2 = v_f32_max_b(mb.v2, y.v2);
            }
            int d0 = dd - (plain << 8);
            int5 bc = {bbase + BOFF - d0, brow, HSLICE(h), 0, 0};
#pragma nounroll
            for (int k = plain; k < seen; ++k) {
                c[0] = ((first + k) & (NB - 1)) << 8;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float64 x = v_f32_ld_tnsr_b(c, scores) * scale;
#ifdef HEADS
                    const float64 e = v_f32_ld_tnsr_b(bc, bias, 0, 0.f, (unsigned)d0 < (unsigned)(BW + 63), 0);
                    x = v_f32_mac_b(v_f32_sel_less_u32_b((uint64)(d0 - lane), (unsigned)BW, e, 0.f), UNITS, x, 0, 1, 0);
#else
                    x = v_f32_mac_b(v_f32_ld_tnsr_b(bc, bias, 0, 0.f, d0 <= BOFF, 0), UNITS, x, 0, 1, 0);
#endif
                    x = v_f32_sel_less_u32_b((uint64)(d0 - lane), (unsigned)reach, x, NEG);
                    XV[4 * k + q] = x;
                    ma.v1 = v_f32_max_b(ma.v1, x);
                    c[0] += 64; bc[0] += 64; d0 -= 64;
                }
            }
            ma.v1 = v_f32_max_b(v_f32_max_b(ma.v1, ma.v2), v_f32_max_b(mb.v1, mb.v2));
            m = REDUCE_MAX64(ma.v1, P8, P4, P2, P1);
            const float64 mm = m * -1.0f;
            float128 sa, sb;
            sa.v1 = 0.f; sa.v2 = 0.f; sb = sa;
#pragma unroll 2
            for (int k = 0; k < seen; ++k) {
                float128 x, y;
                x.v1 = XV[4 * k]; x.v2 = XV[4 * k + 1]; y.v1 = XV[4 * k + 2]; y.v2 = XV[4 * k + 3];
                const bfloat128 e = weights(v_f32_add_x2_b(x, mm, mm)), f = weights(v_f32_add_x2_b(y, mm, mm));
                x = v_convert_bf16_to_f32_all_b(e); y = v_convert_bf16_to_f32_all_b(f);
                sa = v_f32_add_x2_b(sa, x.v1, x.v2); sb = v_f32_add_x2_b(sb, y.v1, y.v2);
                int5 o = {((first + k) & (NB - 1)) << 8, row, b, 0, 0};
#ifdef KV8
                x = v_f32_mul_x2_b(x, pmul, pmul); y = v_f32_mul_x2_b(y, pmul, pmul);
                float256 pa; pa.v1 = x.v1; pa.v2 = x.v2; pa.v3 = y.v1; pa.v4 = y.v2;
                v_f8_st_tnsr(o, P, v_convert_f32_to_f8_all_b(pa, SW_RHNE | SW_CLIP_FP));
#else
                v_bf16_st_tnsr(o, P, e); o[0] += 128;
                v_bf16_st_tnsr(o, P, f);
#endif
            }
            m = m * UNIT;
            s = REDUCE64((sa.v1 + sa.v2) + (sb.v1 + sb.v2), P8, P4, P2, P1);
        }
        for (int k = seen; k < NB; ++k) {
            int5 c = {((first + k) & (NB - 1)) << 8, row, b, 0, 0};
#ifdef KV8
            const char256 z = 0;
            v_i8_st_tnsr(c, P, z);
#else
            const bfloat128 z = 0.f;
            v_bf16_st_tnsr(c, P, z); c[0] += 128;
            v_bf16_st_tnsr(c, P, z);
#endif
        }
        int5 sc = {0, 0, row, b, 0};
        v_f32_st_tnsr(sc, stats, m); sc[1] = 1; v_f32_st_tnsr(sc, stats, s);
#ifdef HEADS
        NEXT_POINT
#else
        if (++t == T) { t = 0; ++hl; }
        if (++row == RR) { row = 0; hl = 0; if (++g == G) { g = 0; ++ch; } }
#endif
    }
}
