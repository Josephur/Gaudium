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
__local__ float64 XV[128];   // one row's masked logits
// 2^(d / 512) of two vectors of keys, 0 from -32768 on
static inline bfloat128 weights(const float128 d)
{
    short128 t = 0;
    t = v_convert_f32_to_i16_b(d.v1, 0, SW_RHNE, t);
    t = v_convert_f32_to_i16_b(d.v2, 1, SW_RHNE, t);
    const bfloat128 f = v_convert_i16_to_bf16_b(v_i16_and_b(t, (short128)511), SW_RHNE);
    bfloat128 q = v_bf16_madd_b(f, (bfloat128)S16_Q2, (bfloat128)S16_Q1);
    q = v_bf16_madd_b(q, f, (bfloat128)1.0f);
    q = v_bf16_form_fp_num_ie_b((char256)v_i16_ash_b(t, (char256)-9), q, q, SW_ADD_BIAS);
    return v_bf16_sel_eq_i16_b(t, (short128)(short)-32768, (bfloat128)0.0f, q);
}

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
#pragma nounroll
    for (int left = isz[0]; left > 0; --left) {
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
        if (++ch == nch) { ch = 0; if (++g == G) { g = 0; ++row; if (++t == T) { t = 0; ++hl; } } }
#else
        if (++t == T) { t = 0; ++hl; }
        if (++row == RR) { row = 0; hl = 0; if (++g == G) { g = 0; ++ch; } }
#endif
    }
}
