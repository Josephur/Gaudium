// gaudium_attn_rows: the front end of full attention for T new tokens, over K/V caches whose row holds every head of a position.
//   a query per token and query head: RMSNorm, RoPE, scale; a key per token and K/V head: RMSNorm, RoPE; its value as it comes.
//   Per head and token the arithmetic is attn_prep's, operation for operation; only the places of the results differ.
//  in0 qg bf16 {.., T}: query head h of token t at channels DH h .. (an output gate may follow the last head)
//  in1 k bf16 {W, T}   in2 v bf16 {W, T}: K/V head g at channels DH g ..; W = DH x the K/V heads
//  in3 qn_w f32 {DH}   in4 kn_w f32 {DH} (lane order)   in5 rope_c, in6 rope_s f32 {128, positions} (attn_prep's tables)
//  in7 cursor int32 {1}: the position of token 0
//  -DKV8: in8 kv8 f32 {32}, the layer's scale table: keys times [4], queries times [0] [16] more than the unit below
//  out0 q {DH J, heads GQ T}: row h T + t is query head h of token t. J K/V heads share a matrix product, whose keys are J DH channels
//      wide: the query lies at the channels its own K/V head has among them, and all others are zero, which add nothing to a score.
//      J = 1 is one product a head. J is a power of two.
//  out1 keys {W, positions}: row p is position p   out2 values {W, positions}: position p is row perm(p). perm stays inside a block of
//      128 rows (256 for FP8 values) and gives them the order in which the softmax stores its probabilities.
//  scalars: T, GQ (query heads of a K/V head), J
// Builds: -DROW_DH=128 (whole-head RoPE) or 256 (RoPE on channels 0 .. 63), and the formats
//   (none)  bf16 keys and values, queries / sqrt(DH)
//   -DV8    bf16 keys, FP8 values V / 2 (attn_vnat8's bytes), queries in the unit of the bf16 scores (attn_qs16's bytes)
//   -DKV8   FP8 keys and values, FP8 queries in that unit. The products read keys and queries at exponent bias 3, which gives
//           back the 1 / 256 of [16], and large queries stay below the largest code (Kv8Layer::new_rows).
// Index space {points, tokens}. A point is 256 channels: first those of the queries, then those of the keys and values. So every point
// writes whole 256-byte vectors of its own, but for the FP8 queries of 128-channel heads with J = 1, which are half vectors.
#ifndef ROW_DH
#define ROW_DH 256
#endif
#if ROW_DH != 128 && ROW_DH != 256
#error "attn_rows: heads of 128 or 256 channels"
#endif
#if defined(V8) && defined(KV8)
#error "attn_rows: one format"
#endif
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
// the pairs of 128-channel heads are half a vector apart, those of the first 64 channels of 256-channel heads a quarter
#if ROW_DH == 128
#define ROPE(x, C, S) ({ float64 _x = (x); float64 _sw = MOVDG_ALL(_x, 2, 3, 0, 1, _x); _x * (C) + _sw * (S); })
#define QSCALE 0.08838834764831845f   // 1 / sqrt(128)
#else
#define ROPE(x, C, S) ({ float64 _x = (x); float64 _sw = MOVDG_ALL(_x, 1, 0, 2, 3, _x); _x * (C) + _sw * (S); })
#define QSCALE 0.0625f
#endif
#define UNIT 738.6598609351492f        // 512 log2 e: scores in 1/512 octaves
#define VORD8(j) (((j) & ~255) + 2 * ((j) & 127) + (((j) >> 7) & 1))
#define VPERM(j) (((j) & ~127) + ((((j) & 127) < 64) ? 2 * ((j) & 127) : 2 * (((j) & 127) - 64) + 1))
#define F8(a_, b_) ({ bfloat256 _w; _w.v1 = (a_); _w.v2 = (b_); v_convert_bf16_to_f8_all_b(_w, SW_LINEAR | SW_RHNE | SW_CLIP_FP); })

// The normalized, rotated 256 channels of point p_ of `x_`: a_ = channels 0 .. 127, b_ = 128 .. 255, each {even, odd} channels.
#if ROW_DH == 128
#define HEADS(x_, p_, a_, b_, w1_, w2_, w3_, w4_) {                                                              \
        int5 xc = {256 * (p_), t, 0, 0, 0};                                                                      \
        a_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_)); xc[0] = 256 * (p_) + 128;                    \
        b_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_));                                              \
        const float64 sa = REDUCE64(a_.v1 * a_.v1 + a_.v2 * a_.v2, P8, P4, P2, P1);                              \
        const float64 sb = REDUCE64(b_.v1 * b_.v1 + b_.v2 * b_.v2, P8, P4, P2, P1);                              \
        const float64 ra = v_rsqrt_f32(sa * inv_n + eps), rb = v_rsqrt_f32(sb * inv_n + eps);                    \
        a_.v1 = a_.v1 * ra * w1_; a_.v2 = a_.v2 * ra * w2_; b_.v1 = b_.v1 * rb * w3_; b_.v2 = b_.v2 * rb * w4_;  \
        a_.v1 = ROPE(a_.v1, C1, S1); a_.v2 = ROPE(a_.v2, C2, S2);                                                \
        b_.v1 = ROPE(b_.v1, C1, S1); b_.v2 = ROPE(b_.v2, C2, S2);                                                \
    }
#else
#define HEADS(x_, p_, a_, b_, w1_, w2_, w3_, w4_) {                                                              \
        int5 xc = {256 * (p_), t, 0, 0, 0};                                                                      \
        a_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_)); xc[0] = 256 * (p_) + 128;                    \
        b_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_));                                              \
        const float64 ss = REDUCE64(a_.v1 * a_.v1 + a_.v2 * a_.v2 + b_.v1 * b_.v1 + b_.v2 * b_.v2, P8, P4, P2, P1); \
        const float64 r = v_rsqrt_f32(ss * inv_n + eps);                                                         \
        a_.v1 = a_.v1 * r * w1_; a_.v2 = a_.v2 * r * w2_; b_.v1 = b_.v1 * r * w3_; b_.v2 = b_.v2 * r * w4_;      \
        a_.v1 = ROPE(a_.v1, C1, S1); a_.v2 = ROPE(a_.v2, C2, S2);                                                \
    }
#endif
#define TIMES(a_, b_, s_) { a_.v1 = a_.v1 * (s_); a_.v2 = a_.v2 * (s_); b_.v1 = b_.v1 * (s_); b_.v2 = b_.v2 * (s_); }

// Query head h_ of token t, in bf16 (qa_ = its channels 0 .. 127, qb_ = 128 .. 255), and zeros at the other channels of its row.
#define OWN(h_) ((((h_) * recip) >> 16) & (J - 1))
#if ROW_DH == 128
#ifdef KV8
#define QUERY(h_, x_) {                                                                                          \
        int5 oc = {0, (h_) * T + t, 0, 0, 0};                                                                    \
        if (J == 1) { v_f8_st_tnsr_partial(oc, q, F8(x_, x_), 127, 0); }                                         \
        else {                                                                                                   \
            const int _g = OWN(h_), _hi = _g & 1;                                                                \
            const minifloat256 _w = F8(v_bf16_mov_b(x_, 0, zero16, _hi, 1), v_bf16_mov_b(x_, 0, zero16, _hi, 0)); \
            for (int _c = 0; _c < J; _c += 2) { oc[0] = 128 * _c; v_f8_st_tnsr(oc, q, v_f8_mov_b(_w, 0, zero8, _c == (_g & ~1), 0)); } \
        }                                                                                                        \
    }
#else
#define QUERY(h_, x_) {                                                                                          \
        int5 oc = {0, (h_) * T + t, 0, 0, 0};                                                                    \
        const int _g = OWN(h_);                                                                                  \
        for (int _c = 0; _c < J; ++_c) { oc[0] = 128 * _c; v_bf16_st_tnsr(oc, q, v_bf16_mov_b(x_, 0, zero16, _c == _g, 0)); } \
    }
#endif
// a point holds two heads
#define PLACE(p_, qa_, qb_) { QUERY(2 * (p_), qa_) QUERY(2 * (p_) + 1, qb_) }
#elif defined(KV8)
#define PLACE(p_, qa_, qb_) {                                                                                    \
        int5 oc = {0, (p_) * T + t, 0, 0, 0};                                                                    \
        const int _g = OWN(p_);                                                                                  \
        const minifloat256 _w = F8(qa_, qb_);                                                                    \
        for (int _c = 0; _c < J; ++_c) { oc[0] = 256 * _c; v_f8_st_tnsr(oc, q, v_f8_mov_b(_w, 0, zero8, _c == _g, 0)); } \
    }
#else
#define PLACE(p_, qa_, qb_) {                                                                                    \
        int5 oc = {0, (p_) * T + t, 0, 0, 0};                                                                    \
        const int _g = OWN(p_);                                                                                  \
        for (int _c = 0; _c < J; ++_c) {                                                                         \
            oc[0] = 256 * _c;       v_bf16_st_tnsr(oc, q, v_bf16_mov_b(qa_, 0, zero16, _c == _g, 0));            \
            oc[0] = 256 * _c + 128; v_bf16_st_tnsr(oc, q, v_bf16_mov_b(qb_, 0, zero16, _c == _g, 0));            \
        }                                                                                                        \
    }
#endif

void main(tensor qg, tensor k, tensor v, tensor qn_w, tensor kn_w, tensor rope_c, tensor rope_s, tensor cursor,
#ifdef KV8
          tensor kv8,
#endif
          tensor q, tensor keys, tensor values, int T, int GQ, int J)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const float eps = 1e-6f, inv_n = 1.0f / (float)ROW_DH;
    const bfloat128 zero16 = 0.f;
#ifdef KV8
    const minifloat256 zero8 = 0.f;
#endif
    int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor));
#ifdef KV8
    int5 kc8 = {4, 0, 0, 0, 0}, sc8 = {16, 0, 0, 0, 0};
    const float kmul = s_f32_ld_g(gen_addr(kc8, kv8));
    const float qscale = s_f32_ld_g(gen_addr(zc, kv8)) * s_f32_ld_g(gen_addr(sc8, kv8)) * UNIT;
#else
    const float qscale = QSCALE;
#endif
    const int W = get_dim_size(k, 0);
    const int own = W >> 8, first = own * GQ;     // points of the keys and values, and of the queries before them
    const int recip = (65535 + GQ) / GQ;          // (h recip) >> 16 is h / GQ for every head
    float64 qw1, qw2, qw3, qw4, kw1, kw2, kw3, kw4;
    {
        int5 wc = {0, 0, 0, 0, 0};
        qw1 = v_f32_ld_tnsr_b(wc, qn_w); kw1 = v_f32_ld_tnsr_b(wc, kn_w); wc[0] = 64;
        qw2 = v_f32_ld_tnsr_b(wc, qn_w); kw2 = v_f32_ld_tnsr_b(wc, kn_w);
#if ROW_DH == 128
        qw3 = qw1; qw4 = qw2; kw3 = kw1; kw4 = kw2;
#else
        wc[0] = 128;
        qw3 = v_f32_ld_tnsr_b(wc, qn_w); kw3 = v_f32_ld_tnsr_b(wc, kn_w); wc[0] = 192;
        qw4 = v_f32_ld_tnsr_b(wc, qn_w); kw4 = v_f32_ld_tnsr_b(wc, kn_w);
#endif
    }
    const int h0 = idx[0], h1 = idx[0] + isz[0], hq = h1 < first ? h1 : first;
    const int t1 = idx[1] + isz[1] < T ? idx[1] + isz[1] : T;
    for (int t = idx[1]; t < t1; ++t) {
        const int pos = cur + t;
        int5 rc = {0, pos, 0, 0, 0};
        const float64 C1 = v_f32_ld_tnsr_b(rc, rope_c), S1 = v_f32_ld_tnsr_b(rc, rope_s);
        rc[0] = 64;
        const float64 C2 = v_f32_ld_tnsr_b(rc, rope_c), S2 = v_f32_ld_tnsr_b(rc, rope_s);
        int i = h0;
        // four points at a time, so that their independent norms overlap
#define QUERIES(n_) {                                                                                            \
            bfloat128 qa[n_], qb[n_];                                                                            \
            _Pragma("unroll")                                                                                    \
            for (int u = 0; u < n_; ++u) {                                                                       \
                float128 a, b;                                                                                   \
                HEADS(qg, i + u, a, b, qw1, qw2, qw3, qw4)                                                       \
                TIMES(a, b, qscale)                                                                              \
                qa[u] = v_convert_f32_to_bf16_all_b(a); qb[u] = v_convert_f32_to_bf16_all_b(b);                  \
                INUNIT(qa[u], qb[u])                                                                             \
            }                                                                                                    \
            _Pragma("unroll")                                                                                    \
            for (int u = 0; u < n_; ++u) PLACE(i + u, qa[u], qb[u])                                              \
            i += n_; }
#ifdef V8
        // (from the rounded queries, as attn_qs16 reads them)
#define INUNIT(a_, b_) {                                                                                         \
            float128 xa = v_convert_bf16_to_f32_all_b(a_), xb = v_convert_bf16_to_f32_all_b(b_);                 \
            TIMES(xa, xb, UNIT)                                                                                  \
            a_ = v_convert_f32_to_bf16_all_b(xa); b_ = v_convert_f32_to_bf16_all_b(xb); }
#else
#define INUNIT(a_, b_)
#endif
        while (i + 4 <= hq) QUERIES(4)
        while (i < hq) QUERIES(1)
#ifdef KV8
#define KEYS(p_, a_, b_) { TIMES(a_, b_, kmul)                                                                   \
            const bfloat128 _ka = v_convert_f32_to_bf16_all_b(a_), _kb = v_convert_f32_to_bf16_all_b(b_);        \
            int5 kc = {256 * (p_), pos, 0, 0, 0}; v_f8_st_tnsr(kc, keys, F8(_ka, _kb)); }
#else
#define KEYS(p_, a_, b_) {                                                                                       \
            int5 kc = {256 * (p_), pos, 0, 0, 0}; v_bf16_st_tnsr(kc, keys, v_convert_f32_to_bf16_all_b(a_));     \
            kc[0] = 256 * (p_) + 128; v_bf16_st_tnsr(kc, keys, v_convert_f32_to_bf16_all_b(b_)); }
#endif
#if defined(V8) || defined(KV8)
#define VALUES(p_) {                                                                                             \
            int5 vc = {256 * (p_), t, 0, 0, 0};                                                                  \
            const bfloat128 _va = v_bf16_mul_b(v_bf16_ld_tnsr_b(vc, v), (bfloat128)0.5f); vc[0] = 256 * (p_) + 128; \
            const bfloat128 _vb = v_bf16_mul_b(v_bf16_ld_tnsr_b(vc, v), (bfloat128)0.5f);                        \
            int5 vo = {256 * (p_), VORD8(pos), 0, 0, 0}; v_f8_st_tnsr(vo, values, F8(_va, _vb)); }
#else
#define VALUES(p_) {                                                                                             \
            int5 vc = {256 * (p_), t, 0, 0, 0};                                                                  \
            const bfloat128 _va = v_bf16_ld_tnsr_b(vc, v); vc[0] = 256 * (p_) + 128;                             \
            const bfloat128 _vb = v_bf16_ld_tnsr_b(vc, v);                                                       \
            int5 vo = {256 * (p_), VPERM(pos), 0, 0, 0}; v_bf16_st_tnsr(vo, values, _va);                        \
            vo[0] = 256 * (p_) + 128; v_bf16_st_tnsr(vo, values, _vb); }
#endif
#define ROWS(n_) {                                                                                               \
            float128 ka[n_], kb[n_];                                                                             \
            _Pragma("unroll")                                                                                    \
            for (int u = 0; u < n_; ++u) HEADS(k, i + u - first, ka[u], kb[u], kw1, kw2, kw3, kw4)               \
            _Pragma("unroll")                                                                                    \
            for (int u = 0; u < n_; ++u) { KEYS(i + u - first, ka[u], kb[u]) VALUES(i + u - first) }             \
            i += n_; }
        while (i + 4 <= h1) ROWS(4)
        while (i < h1) ROWS(1)
    }
}
