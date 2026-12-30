// dsa_idx_stream_gaudi2.c: 48 MiB SRAM descending (newest->oldest) exact threshold-streaming
// top-K indexer kernels for NemoChonk DSA (zero HBM intermediates, zero read-back, zero stale
// workspace, 100% bit-exact vs global sort including ties and causal mask).
//
// Descending-tile exactness:
//   Scanning tiles from newest (highest k_base) down to oldest (k_base = 0):
//   Every key j in the current older tile satisfies j < x for all x in buf and pool.
//   Hence any j with u(j) < tau (the K-th largest key in pool) can never enter global top-K and is
//   dropped; any j with u(j) >= tau strictly beats ties in pool (lower pos wins) and is kept.
//   Ordering [tile (0..4095) || buf[K-n_buf..K) (4096..6143) || pool[0..n_pool) (6144..8191)]
//   is strictly ascending in original pos, so standard lower-index tie-breaking is bit-identical to
//   global exact top-K.
//
// Meta vector layout (i32 {64, T} in SRAM):
//   lane 0: tau (32-bit unsigned threshold; 0 while n_pool < K)
//   lane 1: n_pool (0..K)
//   lane 2: n_buf (0..K, valid elements live at buf[K - n_buf .. K))
//   lane 3: total_passed (cumulative keys passing u >= tau across tiles)
//   lane 4: merge_count (cumulative full VLM merges across tiles)
//   lane 5: need_merge (0 = skip/appended, 1 = pack merge_bm, 2 = empty init)
//
// Builds:
//   -DSTREAM_SCORE: dsa_idx_stream_score_gaudi2.o (specialized H_idx=4/8 BF16 ReLU score + pass_bm/cnt)
//   -DSTREAM_SEL:   dsa_idx_stream_sel_gaudi2.o   (register-QUAD/PAIR/small-pc append + cyclic-pair 2-row NG=4 merge)
//   -DSTREAM_PACK:  dsa_idx_stream_pack_gaudi2.o  (VLM-buffered 2-chunk lockstep aligned merge pack)

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALLI(a, s0, s1, s2, s3) v_i32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define MOVDG_F(a, s0, s1, s2, s3)    v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a))
#define SHUF_LANE(dg_, b_) \
    v_i32_shuffle_b((dg_), (uchar256)((((b_) & 7) | (((b_) >> 3) << 5)) | 0x80), 0, 0)

#if defined(STREAM_SCORE) || defined(STREAM_SEL)
static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}
#endif

#ifdef STREAM_SEL
// Compact 64-bit rank select (used only on odd 1-chunk tail drains -> tiny .text).
static inline int64 selected_lane_compact(int64 rank, unsigned lo, unsigned hi, int nlo) {
    const uchar256 z8 = 0;
    int64 index = v_i32_sel_less_i32_b(rank, nlo, 0, 32);
    int64 word  = v_i32_sel_less_i32_b(rank, nlo, (int)lo, (int)hi);
    rank        = v_i32_sel_less_i32_b(rank, nlo, rank, rank - nlo);
#pragma nounroll
    for (int s = 16; s >= 2; s >>= 1) {
        const int mask = (1 << s) - 1;
        const uchar256 pop = v_i32_popcnt_b(word & mask, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + s);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, s));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    return v_i32_sel_less_i32_b(rank, word & 1, index, index + 1);
}

#define SEL_STEP_PAIR(s_, m_) do { \
    const uchar256 _pa = v_i32_popcnt_b(wa & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _pb = v_i32_popcnt_b(wb & (m_), SW_COUNT_ONES, z8); \
    const int64 _na = *(const int64*)&_pa, _nb = *(const int64*)&_pb; \
    ia = v_i32_sel_less_i32_b(ra, _na, ia, ia + (s_)); \
    ib = v_i32_sel_less_i32_b(rb, _nb, ib, ib + (s_)); \
    wa = v_i32_sel_less_i32_b(ra, _na, wa, v_i32_shr_b(wa, s_)); \
    wb = v_i32_sel_less_i32_b(rb, _nb, wb, v_i32_shr_b(wb, s_)); \
    ra = v_i32_sel_less_i32_b(ra, _na, ra, ra - _na); \
    rb = v_i32_sel_less_i32_b(rb, _nb, rb, rb - _nb); \
} while (0)

#define SELECTED_LANE_PAIR(ra_in_, loA_, hiA_, nloA_, rb_in_, loB_, hiB_, nloB_, outA_, outB_) do { \
    const uchar256 z8 = 0; \
    int64 ra = (ra_in_), rb = (rb_in_); \
    int64 ia = v_i32_sel_less_i32_b(ra, (nloA_), 0, 32); \
    int64 ib = v_i32_sel_less_i32_b(rb, (nloB_), 0, 32); \
    int64 wa = v_i32_sel_less_i32_b(ra, (nloA_), (int)(loA_), (int)(hiA_)); \
    int64 wb = v_i32_sel_less_i32_b(rb, (nloB_), (int)(loB_), (int)(hiB_)); \
    ra = v_i32_sel_less_i32_b(ra, (nloA_), ra, ra - (nloA_)); \
    rb = v_i32_sel_less_i32_b(rb, (nloB_), rb, rb - (nloB_)); \
    SEL_STEP_PAIR(16, 0xFFFF); \
    SEL_STEP_PAIR(8,  0xFF); \
    SEL_STEP_PAIR(4,  0xF); \
    SEL_STEP_PAIR(2,  0x3); \
    outA_ = v_i32_sel_less_i32_b(ra, wa & 1, ia, ia + 1); \
    outB_ = v_i32_sel_less_i32_b(rb, wb & 1, ib, ib + 1); \
} while (0)

// Rotating-DG quarter-word-guarded gather (uniform p/q group masks for Gaudi 2 i32 shuffle;
// 1-copy loop body keeps .text 3.5x smaller while skipping empty 16-lane quarters).
static inline int64 gather_masked(int64 x, int64 index, unsigned lo, unsigned hi) {
    int64 p = (index & 7) | 0x80;
    p = p | v_i32_shl_b(p, 8);
    p = p | v_i32_shl_b(p, 16);
    const uchar256 pp = *(const uchar256*)&p;
    const int64 q = p | 0x20202020;
    const uchar256 pq = *(const uchar256*)&q;
    const int64 group = index >> 4;
    const int64 b8 = index & 8;
    int64 out = 0, rx = x;
#pragma nounroll
    for (int g = 0; g < 4; ++g) {
        const unsigned qw = (g < 2) ? ((lo >> (16 * g)) & 0xFFFFu) : ((hi >> (16 * (g - 2))) & 0xFFFFu);
        if (qw) {
            const int64 d = MOVDG_ALLI(rx, 0, 0, 0, 0);
            const int64 a = v_i32_shuffle_b(d, pp, 0, 0);
            const int64 b = v_i32_shuffle_b(d, pq, 0, 0);
            out = v_i32_sel_eq_i32_b(group, g, v_i32_sel_eq_i32_b(b8, 0, a, b), out);
        }
        rx = MOVDG_ALLI(rx, 1, 2, 3, 0);
    }
    return out;
}

// 2-chunk interleaved rotating-DG quarter-word-guarded gather (uniform p/q group masks,
// compact .text and zero VLM register spills across both STREAM_SEL and STREAM_PACK).
#define GATHER_PAIR(xA_, idxA_, loA_, hiA_, outA_, xB_, idxB_, loB_, hiB_, outB_) do { \
    int64 _pA = ((idxA_) & 7) | 0x80, _pB = ((idxB_) & 7) | 0x80; \
    _pA = _pA | v_i32_shl_b(_pA, 8);  _pB = _pB | v_i32_shl_b(_pB, 8); \
    _pA = _pA | v_i32_shl_b(_pA, 16); _pB = _pB | v_i32_shl_b(_pB, 16); \
    const uchar256 _ppA = *(const uchar256*)&_pA, _ppB = *(const uchar256*)&_pB; \
    const int64 _qA = _pA | 0x20202020, _qB = _pB | 0x20202020; \
    const uchar256 _pqA = *(const uchar256*)&_qA, _pqB = *(const uchar256*)&_qB; \
    const int64 _gA = (idxA_) >> 4, _gB = (idxB_) >> 4; \
    const int64 _b8A = (idxA_) & 8, _b8B = (idxB_) & 8; \
    int64 _oA = 0, _oB = 0, _rA = (xA_), _rB = (xB_); \
    const unsigned _loU = (loA_) | (loB_), _hiU = (hiA_) | (hiB_); \
    _Pragma("nounroll") \
    for (int _g = 0; _g < 4; ++_g) { \
        const unsigned _qw = (_g < 2) ? ((_loU >> (16 * _g)) & 0xFFFFu) : ((_hiU >> (16 * (_g - 2))) & 0xFFFFu); \
        if (_qw) { \
            const int64 _dA = MOVDG_ALLI(_rA, 0, 0, 0, 0), _dB = MOVDG_ALLI(_rB, 0, 0, 0, 0); \
            const int64 _aA = v_i32_shuffle_b(_dA, _ppA, 0, 0), _aB = v_i32_shuffle_b(_dB, _ppB, 0, 0); \
            const int64 _bA = v_i32_shuffle_b(_dA, _pqA, 0, 0), _bB = v_i32_shuffle_b(_dB, _pqB, 0, 0); \
            _oA = v_i32_sel_eq_i32_b(_gA, _g, v_i32_sel_eq_i32_b(_b8A, 0, _aA, _bA), _oA); \
            _oB = v_i32_sel_eq_i32_b(_gB, _g, v_i32_sel_eq_i32_b(_b8B, 0, _aB, _bB), _oB); \
        } \
        _rA = MOVDG_ALLI(_rA, 1, 2, 3, 0); \
        _rB = MOVDG_ALLI(_rB, 1, 2, 3, 0); \
    } \
    outA_ = _oA; outB_ = _oB; \
} while (0)
#elif defined(STREAM_PACK)
// Compact 64-bit rank select (zero ST_TNSR_SQZ, no s=1 popcnt).
static inline int64 selected_lane_compact(int64 rank, unsigned lo, unsigned hi, int nlo) {
    const uchar256 z8 = 0;
    int64 index = v_i32_sel_less_i32_b(rank, nlo, 0, 32);
    int64 word  = v_i32_sel_less_i32_b(rank, nlo, (int)lo, (int)hi);
    rank        = v_i32_sel_less_i32_b(rank, nlo, rank, rank - nlo);
#ifdef STREAM_SEL
#pragma nounroll
    for (int s = 16; s >= 2; s >>= 1) {
        const int m = (1 << s) - 1;
        const uchar256 pop = v_i32_popcnt_b(word & m, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + s);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, s));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
#else
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xFFFF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 16);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 16));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xFF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 8);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 8));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0xF, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 4);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 4));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
    {
        const uchar256 pop = v_i32_popcnt_b(word & 0x3, SW_COUNT_ONES, z8);
        const int64 n = *(const int64*)&pop;
        index = v_i32_sel_less_i32_b(rank, n, index, index + 2);
        word  = v_i32_sel_less_i32_b(rank, n, word, v_i32_shr_b(word, 2));
        rank  = v_i32_sel_less_i32_b(rank, n, rank, rank - n);
    }
#endif
    return v_i32_sel_less_i32_b(rank, word & 1, index, index + 1);
}

// Quarter-word-guarded gather: skips empty 16-lane dual-groups with straight-line VPU shuffle.
static inline int64 gather_masked(int64 x, int64 index, unsigned lo, unsigned hi) {
    int64 p = (index & 7) | 0x80;
    p = p | v_i32_shl_b(p, 8);
    p = p | v_i32_shl_b(p, 16);
    const int64 q = p | 0x20202020;
    const int64 group = index >> 4;
    const int64 b8 = index & 8;
    int64 out = 0;
#define PICK(g, qw) if (qw) { \
    const int64 d = MOVDG_ALLI(x, g, g, g, g); \
    const int64 a = v_i32_shuffle_b(d, *(const uchar256*)&p, 0, 0); \
    const int64 b = v_i32_shuffle_b(d, *(const uchar256*)&q, 0, 0); \
    out = v_i32_sel_eq_i32_b(group, g, v_i32_sel_eq_i32_b(b8, 0, a, b), out); \
}
    PICK(0, lo & 0xFFFFu)
    PICK(1, lo >> 16)
    PICK(2, hi & 0xFFFFu)
    PICK(3, hi >> 16)
#undef PICK
    return out;
}
#endif

#define TSTEP(x_, y_, s_, m_) { const int64 _y = (y_); const int64 _up = v_i32_shl_b(_y & (m_), s_), _dn = v_i32_shr_b(_y, s_) & (m_); \
    const int64 _bt = lane & (s_); x_ = v_i32_sel_eq_i32_b(_bt, 0, (x_ & (m_)) | _up, (x_ & ~(m_)) | _dn); }

#ifdef STREAM_SCORE
// =================================================================================================
// BUILD 1: dsa_idx_stream_score
// =================================================================================================
__local__ float64 XP[4];
__local__ float64 KS_VLM[64];

#define LOAD_RELU_128(joff_, h_) \
    v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_ld_tnsr_b((int5){(joff_), (h_), t, 0, 0}, raw, SW_UNPACK | SW_L0CS), zbf))

#define MUL_H0_512(wv_) do { \
    const float128 _f0 = LOAD_RELU_128(j,       0); \
    const float128 _f1 = LOAD_RELU_128(j + 128, 0); \
    const float128 _f2 = LOAD_RELU_128(j + 256, 0); \
    const float128 _f3 = LOAD_RELU_128(j + 384, 0); \
    a01 = v_f32_mul_x2_b(_f0, (wv_), (wv_)); \
    a23 = v_f32_mul_x2_b(_f1, (wv_), (wv_)); \
    a45 = v_f32_mul_x2_b(_f2, (wv_), (wv_)); \
    a67 = v_f32_mul_x2_b(_f3, (wv_), (wv_)); \
} while (0)

#define ACC_H_512(h_, wv_) do { \
    const float128 _f0 = LOAD_RELU_128(j,       (h_)); \
    const float128 _f1 = LOAD_RELU_128(j + 128, (h_)); \
    const float128 _f2 = LOAD_RELU_128(j + 256, (h_)); \
    const float128 _f3 = LOAD_RELU_128(j + 384, (h_)); \
    a01 = v_f32_mac_x2_b(_f0, (wv_), (wv_), a01); \
    a23 = v_f32_mac_x2_b(_f1, (wv_), (wv_), a23); \
    a45 = v_f32_mac_x2_b(_f2, (wv_), (wv_), a45); \
    a67 = v_f32_mac_x2_b(_f3, (wv_), (wv_), a67); \
} while (0)

// Direct FP32 threshold comparison for all finite normal tau (positive or negative).
// Non-passing keys (s < tau_f, including NaN and -inf) store 0 in tile_uk; exact because
// tau > 0 guarantees n_pool == K with all pool entries >= tau > 0, so no 0 key can enter top-K.
#define EMIT_4_64_ALLTAU(a01_, a23_, joff_, sh_) do { \
    const int _jv = ks_base + (((joff_) & 2047) >> 6); \
    const float128 _s01 = v_f32_mul_x2_b((a01_), KS_VLM[_jv + 0], KS_VLM[_jv + 1]); \
    const float128 _s23 = v_f32_mul_x2_b((a23_), KS_VLM[_jv + 2], KS_VLM[_jv + 3]); \
    const bool64 _m0 = v_f32_cmp_geq_b(_s01.v1, tau_f); \
    const bool64 _m1 = v_f32_cmp_geq_b(_s01.v2, tau_f); \
    const bool64 _m2 = v_f32_cmp_geq_b(_s23.v1, tau_f); \
    const bool64 _m3 = v_f32_cmp_geq_b(_s23.v2, tau_f); \
    const float128 _c01 = v_f32_add_x2_b(_s01, 0.0f, 0.0f); \
    const float128 _c23 = v_f32_add_x2_b(_s23, 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _b2 = *(const int64*)&_c23.v1, _b3 = *(const int64*)&_c23.v2; \
    const int64 _z0 = 0; \
    const int64 _u0 = v_i32_xor_vb(_b0, v_i32_sel_less_i32_b(_b0, 0, -1, sign_s), 0, _z0, _m0, 0); \
    const int64 _u1 = v_i32_xor_vb(_b1, v_i32_sel_less_i32_b(_b1, 0, -1, sign_s), 0, _z0, _m1, 0); \
    const int64 _u2 = v_i32_xor_vb(_b2, v_i32_sel_less_i32_b(_b2, 0, -1, sign_s), 0, _z0, _m2, 0); \
    const int64 _u3 = v_i32_xor_vb(_b3, v_i32_sel_less_i32_b(_b3, 0, -1, sign_s), 0, _z0, _m3, 0); \
    v_i32_st_tnsr(_oc, tile_uk, _u0); _oc[0] += 64; \
    v_i32_st_tnsr(_oc, tile_uk, _u1); _oc[0] += 64; \
    v_i32_st_tnsr(_oc, tile_uk, _u2); _oc[0] += 64; \
    v_i32_st_tnsr(_oc, tile_uk, _u3); _oc[0] += 64; \
    p0 = v_i32_or_vb(p0, (int)(1u << (sh_)), 0, p0, _m0, 0); \
    p1 = v_i32_or_vb(p1, (int)(2u << (sh_)), 0, p1, _m1, 0); \
    p2 = v_i32_or_vb(p2, (int)(4u << (sh_)), 0, p2, _m2, 0); \
    p3 = v_i32_or_vb(p3, (int)(8u << (sh_)), 0, p3, _m3, 0); \
} while (0)

#define LOAD_RELU_INC(c_) ({ \
    const float128 _r = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_ld_tnsr_b((c_), raw, SW_UNPACK | SW_L0CS), zbf)); \
    (c_)[0] += 128; _r; })

#define MUL_H0_512_INC(c_, wv_) do { \
    const float128 _f0 = LOAD_RELU_INC(c_); \
    const float128 _f1 = LOAD_RELU_INC(c_); \
    const float128 _f2 = LOAD_RELU_INC(c_); \
    const float128 _f3 = LOAD_RELU_INC(c_); \
    a01 = v_f32_mul_x2_svv_b((wv_), _f0.v1, _f0.v2); \
    a23 = v_f32_mul_x2_svv_b((wv_), _f1.v1, _f1.v2); \
    a45 = v_f32_mul_x2_svv_b((wv_), _f2.v1, _f2.v2); \
    a67 = v_f32_mul_x2_svv_b((wv_), _f3.v1, _f3.v2); \
} while (0)

#define ACC_H_512_INC(c_, wv_) do { \
    const float128 _f0 = LOAD_RELU_INC(c_); \
    const float128 _f1 = LOAD_RELU_INC(c_); \
    const float128 _f2 = LOAD_RELU_INC(c_); \
    const float128 _f3 = LOAD_RELU_INC(c_); \
    a01 = v_f32_mac_x2_b(_f0, (wv_), (wv_), a01); \
    a23 = v_f32_mac_x2_b(_f1, (wv_), (wv_), a23); \
    a45 = v_f32_mac_x2_b(_f2, (wv_), (wv_), a45); \
    a67 = v_f32_mac_x2_b(_f3, (wv_), (wv_), a67); \
} while (0)

#define EMIT_4_64_ALLPASS(a01_, a23_, joff_) do { \
    const int _jv = ks_base + (((joff_) & 2047) >> 6); \
    const float128 _s01 = v_f32_mul_x2_b((a01_), KS_VLM[_jv + 0], KS_VLM[_jv + 1]); \
    const float128 _s23 = v_f32_mul_x2_b((a23_), KS_VLM[_jv + 2], KS_VLM[_jv + 3]); \
    const float128 _c01 = v_f32_add_x2_b(_s01, 0.0f, 0.0f); \
    const float128 _c23 = v_f32_add_x2_b(_s23, 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _b2 = *(const int64*)&_c23.v1, _b3 = *(const int64*)&_c23.v2; \
    const int64 _m0 = v_i32_sel_less_i32_b(_b0, 0, -1, sign_s); \
    const int64 _m1 = v_i32_sel_less_i32_b(_b1, 0, -1, sign_s); \
    const int64 _m2 = v_i32_sel_less_i32_b(_b2, 0, -1, sign_s); \
    const int64 _m3 = v_i32_sel_less_i32_b(_b3, 0, -1, sign_s); \
    const int64 _x0 = _b0 ^ _m0, _x1 = _b1 ^ _m1, _x2 = _b2 ^ _m2, _x3 = _b3 ^ _m3; \
    const int64 _u0 = v_i32_sel_eq_f32_b(_c01.v1, _c01.v1, _x0, 1); \
    const int64 _u1 = v_i32_sel_eq_f32_b(_c01.v2, _c01.v2, _x1, 1); \
    const int64 _u2 = v_i32_sel_eq_f32_b(_c23.v1, _c23.v1, _x2, 1); \
    const int64 _u3 = v_i32_sel_eq_f32_b(_c23.v2, _c23.v2, _x3, 1); \
    int5 _oc = {(joff_), t, 0, 0, 0}; \
    v_i32_st_tnsr(_oc, tile_uk, _u0); _oc[0] = (joff_) + 64; \
    v_i32_st_tnsr(_oc, tile_uk, _u1); _oc[0] = (joff_) + 128; \
    v_i32_st_tnsr(_oc, tile_uk, _u2); _oc[0] = (joff_) + 192; \
    v_i32_st_tnsr(_oc, tile_uk, _u3); \
} while (0)

#define EMIT_4_64_PARTIAL(a01_, a23_, joff_, sh_) do { \
    const int _jv = ks_base + (((joff_) & 2047) >> 6); \
    const float128 _s01 = v_f32_mul_x2_b((a01_), KS_VLM[_jv + 0], KS_VLM[_jv + 1]); \
    const float128 _s23 = v_f32_mul_x2_b((a23_), KS_VLM[_jv + 2], KS_VLM[_jv + 3]); \
    const float128 _c01 = v_f32_add_x2_b(_s01, 0.0f, 0.0f); \
    const float128 _c23 = v_f32_add_x2_b(_s23, 0.0f, 0.0f); \
    const int64 _b0 = *(const int64*)&_c01.v1, _b1 = *(const int64*)&_c01.v2; \
    const int64 _b2 = *(const int64*)&_c23.v1, _b3 = *(const int64*)&_c23.v2; \
    const int64 _m0 = v_i32_sel_less_i32_b(_b0, 0, -1, sign_s); \
    const int64 _m1 = v_i32_sel_less_i32_b(_b1, 0, -1, sign_s); \
    const int64 _m2 = v_i32_sel_less_i32_b(_b2, 0, -1, sign_s); \
    const int64 _m3 = v_i32_sel_less_i32_b(_b3, 0, -1, sign_s); \
    const int64 _x0 = _b0 ^ _m0, _x1 = _b1 ^ _m1, _x2 = _b2 ^ _m2, _x3 = _b3 ^ _m3; \
    int64 _u0 = v_i32_sel_eq_f32_b(_c01.v1, _c01.v1, _x0, 1); \
    int64 _u1 = v_i32_sel_eq_f32_b(_c01.v2, _c01.v2, _x1, 1); \
    int64 _u2 = v_i32_sel_eq_f32_b(_c23.v1, _c23.v1, _x2, 1); \
    int64 _u3 = v_i32_sel_eq_f32_b(_c23.v2, _c23.v2, _x3, 1); \
    const int64 _jg = lane + (k_base + (joff_)); \
    _u0 = v_i32_sel_less_i32_b(_jg,       p_lim, _u0, 0); \
    _u1 = v_i32_sel_less_i32_b(_jg + 64,  p_lim, _u1, 0); \
    _u2 = v_i32_sel_less_i32_b(_jg + 128, p_lim, _u2, 0); \
    _u3 = v_i32_sel_less_i32_b(_jg + 192, p_lim, _u3, 0); \
    int5 _oc = {(joff_), t, 0, 0, 0}; \
    v_i32_st_tnsr(_oc, tile_uk, _u0); _oc[0] = (joff_) + 64; \
    v_i32_st_tnsr(_oc, tile_uk, _u1); _oc[0] = (joff_) + 128; \
    v_i32_st_tnsr(_oc, tile_uk, _u2); _oc[0] = (joff_) + 192; \
    v_i32_st_tnsr(_oc, tile_uk, _u3); \
    p0 |= v_i32_sel_geq_i32_b(_u0 ^ sign_s, tau_s, (int)(1u << (sh_)), 0); \
    p1 |= v_i32_sel_geq_i32_b(_u1 ^ sign_s, tau_s, (int)(2u << (sh_)), 0); \
    p2 |= v_i32_sel_geq_i32_b(_u2 ^ sign_s, tau_s, (int)(4u << (sh_)), 0); \
    p3 |= v_i32_sel_geq_i32_b(_u3 ^ sign_s, tau_s, (int)(8u << (sh_)), 0); \
} while (0)

void main(tensor raw, tensor w_eff, tensor k_scale, tensor cursor, tensor meta,
          tensor tile_uk, tensor pass_bm, tensor pass_cnt,
          int k_base, int coff, int flags)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H_idx = get_dim_size(raw, 1);
    const int NG_TILE = get_dim_size(pass_bm, 1);
    const int S = get_dim_size(pass_cnt, 1);
    const int g_per_s = NG_TILE / S;
    const int is_first = flags & 1;
    const int cur = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cursor)) + coff;

    const int max_p = cur + (idx[1] + isz[1] - 1);
    if (k_base + 2048 * (idx[0] * g_per_s) > max_p) {
        const int64 z = 0;
        for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
            for (int s = idx[0]; s < idx[0] + isz[0]; ++s) {
                const int g0 = s * g_per_s;
                for (int g = g0; g < g0 + g_per_s; ++g) {
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, z);
                }
                v_i32_st_tnsr((int5){0, s, t, 0, 0}, pass_cnt, z);
            }
        }
        return;
    }

    const int64 lane = (int64)read_lane_id_4b_b();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    XP[0] = (float64)xor_pat(l16, 8);
    XP[1] = (float64)xor_pat(l16, 4);
    XP[2] = (float64)xor_pat(l16, 2);
    XP[3] = (float64)xor_pat(l16, 1);
    const bfloat128 zbf = (bfloat128)0.0bf;
    const int sign_s = (int)0x80000000u;
    int ks_loaded = 0;

    for (int t = idx[1]; t < idx[1] + isz[1]; ++t) {
        const int p = cur + t;
        const int p_lim = p + 1;
        if (k_base + 2048 * (idx[0] * g_per_s) > p) {
            const int64 z = 0;
            for (int s = idx[0]; s < idx[0] + isz[0]; ++s) {
                const int g0 = s * g_per_s;
                for (int g = g0; g < g0 + g_per_s; ++g) {
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, z);
                }
                v_i32_st_tnsr((int5){0, s, t, 0, 0}, pass_cnt, z);
            }
            continue;
        }
        if (!ks_loaded && NG_TILE <= 2) {
            const int v_lo = idx[0] * g_per_s * 32;
            const int v_hi = (idx[0] + isz[0]) * g_per_s * 32;
            for (int v = v_lo; v < v_hi; v += 4) {
                int5 sc = {64 * v, 0, 0, 0, 0};
                KS_VLM[v + 0] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                KS_VLM[v + 1] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                KS_VLM[v + 2] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                KS_VLM[v + 3] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS);
            }
            ks_loaded = 1;
        }
        const unsigned tau = is_first ? 0u : s_u32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, meta));
        const unsigned tau_eff = (tau == 0u) ? 1u : tau;
        const int tau_s = (int)(tau_eff ^ 0x80000000u);

        float wh[16];
        for (int h = 0; h < H_idx; ++h) {
            wh[h] = s_f32_ld_g(gen_addr((int5){h, t, 0, 0, 0}, w_eff));
        }
        const float w0 = wh[0];
        const float w1 = (H_idx > 1) ? wh[1] : 0.f;
        const float w2 = (H_idx > 2) ? wh[2] : 0.f;
        const float w3 = (H_idx > 3) ? wh[3] : 0.f;
        const float w4 = (H_idx > 4) ? wh[4] : 0.f;
        const float w5 = (H_idx > 5) ? wh[5] : 0.f;
        const float w6 = (H_idx > 6) ? wh[6] : 0.f;
        const float w7 = (H_idx > 7) ? wh[7] : 0.f;

        for (int s = idx[0]; s < idx[0] + isz[0]; ++s) {
            const int g0 = s * g_per_s;
            const int g1 = g0 + g_per_s;
            if (k_base + 2048 * g0 > p) {
                const int64 z = 0;
                for (int g = g0; g < g1; ++g) {
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, z);
                }
                v_i32_st_tnsr((int5){0, s, t, 0, 0}, pass_cnt, z);
                continue;
            }
            int64 pc_acc = 0;
            for (int g = g0; g < g1; ++g) {
                if (k_base + 2048 * g > p) {
                    const int64 z = 0;
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, z);
                    continue;
                }
                if (NG_TILE > 2) {
                    for (int v = 0; v < 32; v += 4) {
                        int5 sc = {2048 * g + 64 * v, 0, 0, 0, 0};
                        KS_VLM[v + 0] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                        KS_VLM[v + 1] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                        KS_VLM[v + 2] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS); sc[0] += 64;
                        KS_VLM[v + 3] = v_f32_ld_tnsr_b(sc, k_scale, SW_L0CS);
                    }
                }
                const int ks_base = (NG_TILE <= 2) ? (32 * g) : 0;
                const int full_valid = (k_base + 2048 * g + 2047 <= p);
                const int all_pass = full_valid && (tau == 0u);
                const int tau_fast = full_valid
                    && ((tau >= 0x00800000u && tau <= 0x7F7FFFFFu)
                        || (tau >= 0x80800000u && tau <= 0xFF7FFFFFu));
                const unsigned tau_fb = (tau >= 0x80000000u) ? (tau ^ 0x80000000u) : (~tau);
                const float tau_f = *(const float*)&tau_fb;
                int64 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if (tau_fast && H_idx == 4) {
                    int5 c0 = {2048 * g, 0, t, 0, 0};
                    int5 c1 = {2048 * g, 1, t, 0, 0};
                    int5 c2 = {2048 * g, 2, t, 0, 0};
                    int5 c3 = {2048 * g, 3, t, 0, 0};
                    int5 _oc = {2048 * g, t, 0, 0, 0};
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512_INC(c0, w0);
                        ACC_H_512_INC(c1, w1);
                        ACC_H_512_INC(c2, w2);
                        ACC_H_512_INC(c3, w3);
                        const int sh = 8 * q;
                        EMIT_4_64_ALLTAU(a01, a23, j,       sh);
                        EMIT_4_64_ALLTAU(a45, a67, j + 256, sh + 4);
                    }
                } else if (tau_fast && H_idx == 8) {
                    int5 c0 = {2048 * g, 0, t, 0, 0};
                    int5 c1 = {2048 * g, 1, t, 0, 0};
                    int5 c2 = {2048 * g, 2, t, 0, 0};
                    int5 c3 = {2048 * g, 3, t, 0, 0};
                    int5 c4 = {2048 * g, 4, t, 0, 0};
                    int5 c5 = {2048 * g, 5, t, 0, 0};
                    int5 c6 = {2048 * g, 6, t, 0, 0};
                    int5 c7 = {2048 * g, 7, t, 0, 0};
                    int5 _oc = {2048 * g, t, 0, 0, 0};
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512_INC(c0, w0);
                        ACC_H_512_INC(c1, w1);
                        ACC_H_512_INC(c2, w2);
                        ACC_H_512_INC(c3, w3);
                        ACC_H_512_INC(c4, w4);
                        ACC_H_512_INC(c5, w5);
                        ACC_H_512_INC(c6, w6);
                        ACC_H_512_INC(c7, w7);
                        const int sh = 8 * q;
                        EMIT_4_64_ALLTAU(a01, a23, j,       sh);
                        EMIT_4_64_ALLTAU(a45, a67, j + 256, sh + 4);
                    }
                } else if (all_pass && H_idx == 4) {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512(w0); ACC_H_512(1, w1); ACC_H_512(2, w2); ACC_H_512(3, w3);
                        EMIT_4_64_ALLPASS(a01, a23, j);
                        EMIT_4_64_ALLPASS(a45, a67, j + 256);
                    }
                } else if (all_pass && H_idx == 8) {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512(w0); ACC_H_512(1, w1); ACC_H_512(2, w2); ACC_H_512(3, w3);
                        ACC_H_512(4, w4); ACC_H_512(5, w5); ACC_H_512(6, w6); ACC_H_512(7, w7);
                        EMIT_4_64_ALLPASS(a01, a23, j);
                        EMIT_4_64_ALLPASS(a45, a67, j + 256);
                    }
                } else if (all_pass) {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512(w0);
#pragma nounroll
                        for (int h = 1; h < H_idx; ++h) {
                            const float wv = wh[h];
                            ACC_H_512(h, wv);
                        }
                        EMIT_4_64_ALLPASS(a01, a23, j);
                        EMIT_4_64_ALLPASS(a45, a67, j + 256);
                    }
                } else {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const int j = 2048 * g + 512 * q;
                        float128 a01, a23, a45, a67;
                        MUL_H0_512(w0);
#pragma nounroll
                        for (int h = 1; h < H_idx; ++h) {
                            const float wv = wh[h];
                            ACC_H_512(h, wv);
                        }
                        const int sh = 8 * q;
                        EMIT_4_64_PARTIAL(a01, a23, j,       sh);
                        EMIT_4_64_PARTIAL(a45, a67, j + 256, sh + 4);
                    }
                }
                if (all_pass) {
                    const int64 all1 = -1;
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, all1);
                    pc_acc = pc_acc + 32;
                } else {
                    int64 x = (p0 | p1) | (p2 | p3);
                    const uchar256 bc = v_i32_popcnt_b(x, SW_COUNT_ONES, (uchar256)0);
                    pc_acc = pc_acc + *(const int64*)&bc;
                    TSTEP(x, MOVDG_ALLI(x, 1, 0, 3, 2), 16, 0x0000FFFF)
                    TSTEP(x, v_i32_shuffle_b(x, (uchar256)XP[0], 0, 0), 8, 0x00FF00FF)
                    TSTEP(x, v_i32_shuffle_b(x, (uchar256)XP[1], 0, 0), 4, 0x0F0F0F0F)
                    TSTEP(x, v_i32_shuffle_b(x, (uchar256)XP[2], 0, 0), 2, 0x33333333)
                    TSTEP(x, v_i32_shuffle_b(x, (uchar256)XP[3], 0, 0), 1, 0x55555555)
                    v_i32_st_tnsr((int5){0, g, t, 0, 0}, pass_bm, x);
                }
            }
            int64 h = pc_acc;
            h = h + MOVDG_ALLI(h, 1, 2, 3, 0);
            h = h + MOVDG_ALLI(h, 2, 3, 0, 1);
            h = h + v_i32_shuffle_b(h, (uchar256)XP[0], 0, 0);
            h = h + v_i32_shuffle_b(h, (uchar256)XP[1], 0, 0);
            h = h + v_i32_shuffle_b(h, (uchar256)XP[2], 0, 0);
            h = h + v_i32_shuffle_b(h, (uchar256)XP[3], 0, 0);
            v_i32_st_tnsr((int5){0, s, t, 0, 0}, pass_cnt, h);
        }
    }
}

#elif defined(STREAM_SEL)
// VLM layout (total = 208 vectors = 53,248 B <= 80 KiB Large VLM; 0 SFU lookups):
__local__ int64 U_UK[128];
__local__ int64 PL[80];
__local__ int TB_MASK5[5];
#define CAND   32
#define PLB    32
#define WIN_A  64
#define WIN_B  68
#define CAND_A 72
#define CAND_B 76

#define UPTO(B_, g_) ({ const int64 _n = v_i32_min_b(v_i32_max_b(((B_) + lane64) - 2048 * (g_), 0), 2048) >> 6; \
    v_i32_sel_eq_i32_b(_n, 32, -1, v_i32_shl_b(one32, _n) - 1); })

#define SWAPB(a_, b_, s_, m_) { const int64 _x = (v_i32_shr_b(a_, s_) ^ b_) & (m_); b_ = b_ ^ _x; a_ = a_ ^ v_i32_shl_b(_x, s_); }

#define BITPLANES_SWAPB_STORE(dst_arr_, dst_base_, g_) do { \
    SWAPB(vb0, vb4, 4, 0x0F0F0F0F) SWAPB(vb1, vb5, 4, 0x0F0F0F0F) SWAPB(vb2, vb6, 4, 0x0F0F0F0F) SWAPB(vb3, vb7, 4, 0x0F0F0F0F) \
    SWAPB(vb0, vb2, 2, 0x33333333) SWAPB(vb1, vb3, 2, 0x33333333) SWAPB(vb4, vb6, 2, 0x33333333) SWAPB(vb5, vb7, 2, 0x33333333) \
    SWAPB(vb0, vb1, 1, 0x55555555) SWAPB(vb2, vb3, 1, 0x55555555) SWAPB(vb4, vb5, 1, 0x55555555) SWAPB(vb6, vb7, 1, 0x55555555) \
    dst_arr_[(dst_base_) + 0  + (g_)] = vb0; dst_arr_[(dst_base_) + 4  + (g_)] = vb1; \
    dst_arr_[(dst_base_) + 8  + (g_)] = vb2; dst_arr_[(dst_base_) + 12 + (g_)] = vb3; \
    dst_arr_[(dst_base_) + 16 + (g_)] = vb4; dst_arr_[(dst_base_) + 20 + (g_)] = vb5; \
    dst_arr_[(dst_base_) + 24 + (g_)] = vb6; dst_arr_[(dst_base_) + 28 + (g_)] = vb7; \
} while (0)

#define REDUCE64(h_) do { \
    (h_) = (h_) + MOVDG_ALLI((h_), 1, 2, 3, 0); \
    (h_) = (h_) + MOVDG_ALLI((h_), 2, 3, 0, 1); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P8, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P4, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P2, 0, 0); \
    (h_) = (h_) + v_i32_shuffle_b((h_), P1, 0, 0); \
} while (0)

#define REDUCE64_PAIR(ha_, hb_) do { \
    (ha_) = (ha_) + MOVDG_ALLI((ha_), 1, 2, 3, 0); (hb_) = (hb_) + MOVDG_ALLI((hb_), 1, 2, 3, 0); \
    (ha_) = (ha_) + MOVDG_ALLI((ha_), 2, 3, 0, 1); (hb_) = (hb_) + MOVDG_ALLI((hb_), 2, 3, 0, 1); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P8, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P8, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P4, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P4, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P2, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P2, 0, 0); \
    (ha_) = (ha_) + v_i32_shuffle_b((ha_), P1, 0, 0); (hb_) = (hb_) + v_i32_shuffle_b((hb_), P1, 0, 0); \
} while (0)

#define TALLY4(x0_, x1_, x2_, x3_) ({ \
    const uchar256 _z = 0; \
    const uchar256 _c0 = v_i32_popcnt_b((x0_), SW_COUNT_ONES, _z); \
    const uchar256 _c1 = v_i32_popcnt_b((x1_), SW_COUNT_ONES, _z); \
    const uchar256 _c2 = v_i32_popcnt_b((x2_), SW_COUNT_ONES, _z); \
    const uchar256 _c3 = v_i32_popcnt_b((x3_), SW_COUNT_ONES, _z); \
    int64 _h = (*(const int64*)&_c0 + *(const int64*)&_c1) + (*(const int64*)&_c2 + *(const int64*)&_c3); \
    REDUCE64(_h); _h; })

#define TALLY2(x0_, x1_) ({ \
    const uchar256 _z = 0; \
    const uchar256 _c0 = v_i32_popcnt_b((x0_), SW_COUNT_ONES, _z); \
    const uchar256 _c1 = v_i32_popcnt_b((x1_), SW_COUNT_ONES, _z); \
    int64 _h = *(const int64*)&_c0 + *(const int64*)&_c1; \
    REDUCE64(_h); _h; })

#define TALLY1(x0_) ({ \
    const uchar256 _z = 0; \
    const uchar256 _c0 = v_i32_popcnt_b((x0_), SW_COUNT_ONES, _z); \
    int64 _h = *(const int64*)&_c0; \
    REDUCE64(_h); _h; })

static inline int64 pack_meta_vec(int64 lane, int64 tau_v, int n_pool, int n_buf, int tot_pass, int m_cnt, int need_m) {
    int64 vm = 0;
    vm = v_i32_sel_eq_i32_b(lane, 0, tau_v,    vm);
    vm = v_i32_sel_eq_i32_b(lane, 1, n_pool,   vm);
    vm = v_i32_sel_eq_i32_b(lane, 2, n_buf,    vm);
    vm = v_i32_sel_eq_i32_b(lane, 3, tot_pass, vm);
    vm = v_i32_sel_eq_i32_b(lane, 4, m_cnt,    vm);
    vm = v_i32_sel_eq_i32_b(lane, 5, need_m,   vm);
    return vm;
}

// Compact bitplane builder using U_UK[64..71] (free during 2-row merge) to keep .text < 64 KiB.
#define BUILD_PL_ROW(row_, nb_, np_, buf_vlm_off_, dst_arr_, dst_base_) do { \
    _Pragma("nounroll") \
    for (int _g = 0; _g < 4; ++_g) { \
        if ((_g == 2 && (nb_) == 0) || (_g == 3 && (np_) == 0)) { \
            const int64 _z = 0; \
            _Pragma("nounroll") \
            for (int _k = 0; _k < 32; _k += 4) dst_arr_[(dst_base_) + _k + _g] = _z; \
            continue; \
        } \
        _Pragma("nounroll") \
        for (int _r = 0; _r < 8; ++_r) { \
            int64 _s0, _s1, _s2, _s3; \
            if (_g < 2) { \
                int5 _c = {2048 * _g + 64 * _r, (row_), 0, 0, 0}; \
                _s0 = v_i32_ld_tnsr_b(_c, tile_uk, SW_L0CS); _c[0] += 512; \
                _s1 = v_i32_ld_tnsr_b(_c, tile_uk, SW_L0CS); _c[0] += 512; \
                _s2 = v_i32_ld_tnsr_b(_c, tile_uk, SW_L0CS); _c[0] += 512; \
                _s3 = v_i32_ld_tnsr_b(_c, tile_uk, SW_L0CS); \
            } else if (_g == 2) { \
                const int _b = (buf_vlm_off_) + _r; \
                _s0 = U_UK[_b]; _s1 = U_UK[_b + 8]; _s2 = U_UK[_b + 16]; _s3 = U_UK[_b + 24]; \
            } else { \
                int5 _c = {64 * _r, (row_), 0, 0, 0}; \
                _s0 = v_i32_ld_tnsr_b(_c, pool_uk, SW_L0CS); _c[0] += 512; \
                _s1 = v_i32_ld_tnsr_b(_c, pool_uk, SW_L0CS); _c[0] += 512; \
                _s2 = v_i32_ld_tnsr_b(_c, pool_uk, SW_L0CS); _c[0] += 512; \
                _s3 = v_i32_ld_tnsr_b(_c, pool_uk, SW_L0CS); \
            } \
            uchar256 _w = 0; \
            _w = v_u8_shuffle_b(*(const uchar256*)&_s0, B0, 0, _w); \
            _w = v_u8_shuffle_b(*(const uchar256*)&_s1, B1, 0, _w); \
            _w = v_u8_shuffle_b(*(const uchar256*)&_s2, B2, 0, _w); \
            _w = v_u8_shuffle_b(*(const uchar256*)&_s3, B3, 0, _w); \
            U_UK[64 + _r] = *(const int64*)&_w; \
        } \
        int64 vb0 = U_UK[64], vb1 = U_UK[65], vb2 = U_UK[66], vb3 = U_UK[67]; \
        int64 vb4 = U_UK[68], vb5 = U_UK[69], vb6 = U_UK[70], vb7 = U_UK[71]; \
        BITPLANES_SWAPB_STORE(dst_arr_, dst_base_, _g); \
    } \
} while (0)

#define TRANSPOSE_STORE_MBM(x_, g_, row_) do { \
    int64 _tx = (x_); \
    TSTEP(_tx, MOVDG_ALLI(_tx, 1, 0, 3, 2), 16, 0x0000FFFF) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P8, 0, 0), 8, 0x00FF00FF) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P4, 0, 0), 4, 0x0F0F0F0F) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P2, 0, 0), 2, 0x33333333) \
    TSTEP(_tx, v_i32_shuffle_b(_tx, P1, 0, 0), 1, 0x55555555) \
    v_i32_st_tnsr((int5){0, (g_), (row_), 0, 0}, merge_bm, _tx); \
} while (0)

#define EMIT_BUF_VEC(ru_, rp_, cpc_) do { \
    v_uk  = v_i32_sel_geq_i32_b(lane, nbuf_l, (ru_), v_uk); \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf_l, (rp_), v_pos); \
    nbuf_l += (cpc_); \
    if (nbuf_l >= 64) { \
        const int5 _oc = {out_r, t, 0, 0, 0}; \
        v_i32_st_tnsr(_oc, buf_uk,  v_uk); \
        v_i32_st_tnsr(_oc, buf_pos, v_pos); \
        out_r += 64; nbuf_l -= 64; v_uk = (ru_); v_pos = (rp_); \
    } \
} while (0)

#define EMIT_BUF_SCALAR(uv_, pv_) do { \
    v_uk  = v_i32_sel_eq_i32_b(lane, nbuf_l, (uv_), v_uk); \
    v_pos = v_i32_sel_eq_i32_b(lane, nbuf_l, (pv_), v_pos); \
    if (++nbuf_l == 64) { \
        const int5 _oc = {out_r, t, 0, 0, 0}; \
        v_i32_st_tnsr(_oc, buf_uk,  v_uk); \
        v_i32_st_tnsr(_oc, buf_pos, v_pos); \
        out_r += 64; nbuf_l = 0; \
    } \
} while (0)

// Single-pending register drain (PAIR compaction -> zero VLM spills, compact .text < 64 KiB)
#define DRAIN_APPEND_1() do { \
    if (has_q) { \
        const int64 _s0 = selected_lane_compact((lane - nbuf_l) & 63, qlo0, qhi0, qnlo0); \
        EMIT_BUF_VEC(gather_masked(qu0, _s0, qlo0, qhi0), _s0 + (k_base + qbs0), qpc0); \
        has_q = 0; \
    } \
} while (0)

void main(tensor tile_uk, tensor pass_bm, tensor pass_cnt, tensor pool_uk, tensor cursor,
          tensor buf_uk, tensor buf_pos, tensor meta, tensor merge_bm,
          int K, int k_base, int coff, int flags)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int T = get_dim_size(tile_uk, 1);
    const int S = get_dim_size(pass_cnt, 1);
    const int is_first = flags & 1;
    const int is_last = (flags >> 1) & 1;
    const int cur = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cursor)) + coff;

    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 one32 = 1, lane64 = 64 - lane;
    const uchar256 z_u8 = 0;

    int xor_ready = 0;
    uchar256 P8 = 0, P4 = 0, P2 = 0, P1 = 0;

    const int stride = (T < 24) ? T : 24;
    const int full48 = (T / 48) * 48;

    for (int ci = idx[0]; ci < idx[0] + isz[0]; ++ci) {
        int blk = 0;
        int tail_t = full48 + ci;
        int pair_step = 0;

        for (;;) {
            int t = -1;
            int has_partner = 0;
            if (blk < full48) {
                t = blk + 2 * ci + pair_step;
                has_partner = (pair_step == 0);
                if (pair_step == 0) {
                    pair_step = 1;
                } else {
                    pair_step = 0;
                    blk += 48;
                }
            } else if (tail_t < T) {
                t = tail_t;
                tail_t += stride;
            } else {
                break;
            }

            const int p = cur + t;
            int pc = 0;
            for (int s = 0; s < S; ++s) {
                pc += s_i32_ld_g(gen_addr((int5){0, s, t, 0, 0}, pass_cnt));
            }

            if (!is_first && pc == 0) {
                const int nb_chk = is_last ? s_i32_ld_g(gen_addr((int5){2, t, 0, 0, 0}, meta)) : 0;
                if (!is_last || nb_chk == 0) {
                    const int5 mc = {0, t, 0, 0, 0};
                    const int64 mv = v_i32_ld_tnsr_b(mc, meta);
                    v_i32_st_tnsr(mc, meta, v_i32_sel_eq_i32_b(lane, 5, 0, mv));
                    continue;
                }
            }
            if (is_first && pc == 0) {
                v_i32_st_tnsr((int5){0, t, 0, 0, 0}, meta, pack_meta_vec(lane, 0, 0, 0, 0, 0, 2));
                continue;
            }

            unsigned tau = 0u;
            int n_pool = 0, n_buf = 0, tot_pass = 0, m_cnt = 0;
            if (!is_first) {
                int5 mc = {0, t, 0, 0, 0};
                tau      = s_u32_ld_g(gen_addr(mc, meta)); mc[0] = 1;
                n_pool   = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 2;
                n_buf    = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 3;
                tot_pass = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 4;
                m_cnt    = s_i32_ld_g(gen_addr(mc, meta));
            }
            tot_pass += pc;

            // FAST ALIGNED APPEND PATH (register-only QUAD + GATHER_PAIR, zero VLM spills)
            if (!is_first && !is_last && n_pool == K && (n_buf + pc <= K) && pc > 0) {
                const int dst_start = K - n_buf - pc;
                const int dst_end = K - n_buf;
                const int hi_rem = dst_end & 63;
                const int hi_vec = dst_end & ~63;
                int64 old_hi_uk = 0, old_hi_pos = -1;
                if (hi_rem > 0) {
                    const int5 hc = {hi_vec, t, 0, 0, 0};
                    old_hi_uk  = v_i32_ld_tnsr_b(hc, buf_uk);
                    old_hi_pos = v_i32_ld_tnsr_b(hc, buf_pos);
                }
                for (int gs = 0; gs < 2; ++gs) {
                    int5 pc0 = {0, gs, t, 0, 0}; prefetch((__global__ void*)gen_addr(pc0, pass_bm));
                    pc0[0] = 32; prefetch((__global__ void*)gen_addr(pc0, pass_bm));
                }
                int out_r = dst_start & ~63;
                int nbuf_l = dst_start & 63;
                int64 v_uk = 0, v_pos = 0;
#pragma nounroll
                for (int gs = 0; gs < 2; ++gs) {
                    int has_q = 0;
                    unsigned qlo0 = 0, qhi0 = 0;
                    int qnlo0 = 0, qpc0 = 0, qbs0 = 0;
                    int64 qu0 = 0;

#pragma nounroll
                    for (int chunk = 0; chunk <= 32; ++chunk) {
                        const unsigned wlo = (chunk < 32) ? s_u32_ld_g(gen_addr((int5){chunk,      gs, t, 0, 0}, pass_bm)) : 0u;
                        const unsigned whi = (chunk < 32) ? s_u32_ld_g(gen_addr((int5){32 + chunk, gs, t, 0, 0}, pass_bm)) : 0u;
                        if (chunk < 32 && (wlo | whi) == 0u) continue;
                        const int base = 2048 * gs + 64 * chunk;
                        const int nlo = (chunk < 32) ? (int)s_u32_popcnt(wlo, SW_COUNT_ONES) : 0;
                        const int c_pc = (chunk < 32) ? (nlo + (int)s_u32_popcnt(whi, SW_COUNT_ONES)) : 0;

                        if (chunk < 32 && c_pc >= 5 && (c_pc < 64 || nbuf_l != 0 || has_q)) {
                            const int64 uv = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, tile_uk);
                            if (!has_q) {
                                qlo0 = wlo; qhi0 = whi; qnlo0 = nlo; qpc0 = c_pc; qbs0 = base; qu0 = uv; has_q = 1;
                            } else {
                                const int nb0 = nbuf_l;
                                const int nb1 = (nb0 + qpc0) & 63;
                                int64 s0, s1, ru0, ru1;
                                SELECTED_LANE_PAIR(
                                    (lane - nb0) & 63, qlo0, qhi0, qnlo0,
                                    (lane - nb1) & 63, wlo,  whi,  nlo, s0, s1);
                                GATHER_PAIR(qu0, s0, qlo0, qhi0, ru0, uv, s1, wlo, whi, ru1);
                                EMIT_BUF_VEC(ru0, s0 + (k_base + qbs0), qpc0);
                                EMIT_BUF_VEC(ru1, s1 + (k_base + base), c_pc);
                                has_q = 0;
                            }
                            continue;
                        }

                        DRAIN_APPEND_1();
                        if (chunk == 32) break;

                        if (c_pc <= 4) {
                            unsigned m = wlo;
                            for (int hf = 0; hf < 2; ++hf) {
                                if (hf == 1) m = whi;
                                while (m) {
                                    const int b = 32 * hf + (int)s_u32_find_first(m, SW_FIND_ONE | SW_LSB);
                                    m &= m - 1u;
                                    const int uv = s_i32_ld_g(gen_addr((int5){base + b, t, 0, 0, 0}, tile_uk));
                                    EMIT_BUF_SCALAR(uv, k_base + base + b);
                                }
                            }
                            continue;
                        }

                        // c_pc == 64 && nbuf_l == 0 && !has_q: direct aligned vector copy
                        const int64 uvec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, tile_uk);
                        const int5 oc = {out_r, t, 0, 0, 0};
                        v_i32_st_tnsr(oc, buf_uk, uvec);
                        v_i32_st_tnsr(oc, buf_pos, lane + (k_base + base));
                        out_r += 64;
                    }
                }
                if (nbuf_l > 0) {
                    const int5 oc = {out_r, t, 0, 0, 0};
                    v_i32_st_tnsr(oc, buf_uk,  v_i32_sel_less_i32_b(lane, nbuf_l, v_uk, old_hi_uk));
                    v_i32_st_tnsr(oc, buf_pos, v_i32_sel_less_i32_b(lane, nbuf_l, v_pos, old_hi_pos));
                }
                v_i32_st_tnsr((int5){0, t, 0, 0, 0}, meta, pack_meta_vec(lane, (int)tau, n_pool, n_buf + pc, tot_pass, m_cnt, 0));
                continue;
            }

            if (!xor_ready) {
                P8 = xor_pat(l16, 8); P4 = xor_pat(l16, 4); P2 = xor_pat(l16, 2); P1 = xor_pat(l16, 1);
                TB_MASK5[0] = 0x55555555; TB_MASK5[1] = 0x33333333;
                TB_MASK5[2] = 0x0F0F0F0F; TB_MASK5[3] = 0x00FF00FF; TB_MASK5[4] = 0x0000FFFF;
                xor_ready = 1;
            }

            const int n_total = pc + n_buf + n_pool;

            // 2-ROW LOCKSTEP INTERLEAVED MERGE PATH
            if (has_partner && pc > 0 && n_total > K && (k_base + 2048 <= p) && (n_pool == 0 || n_pool == K)) {
                const int tb_idx = t + 1;
                int pcB = 0;
                for (int s = 0; s < S; ++s) {
                    pcB += s_i32_ld_g(gen_addr((int5){0, s, tb_idx, 0, 0}, pass_cnt));
                }
                int npB = 0, nbB = 0, tpB = 0, mcB = 0;
                if (!is_first) {
                    int5 mc = {1, tb_idx, 0, 0, 0};
                    npB = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 2;
                    nbB = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 3;
                    tpB = s_i32_ld_g(gen_addr(mc, meta)); mc[0] = 4;
                    mcB = s_i32_ld_g(gen_addr(mc, meta));
                }
                const int ntB = pcB + nbB + npB;
                const int can_pair = (pcB > 0) && (ntB > K) && (npB == 0 || npB == K) &&
                                     (is_first || is_last || npB != K || nbB + pcB > K);
                if (can_pair) {
                    tpB += pcB;
                    if (n_buf > 0) {
                        const int bsA = K - n_buf;
#pragma nounroll
                        for (int v = 0; v < 32; ++v) {
                            if (64 * (v + 1) <= bsA) U_UK[v] = 0;
                            else {
                                const int64 bv = v_i32_ld_tnsr_b((int5){64 * v, t, 0, 0, 0}, buf_uk);
                                U_UK[v] = (64 * v >= bsA) ? bv : v_i32_sel_geq_i32_b(lane + 64 * v, bsA, bv, 0);
                            }
                        }
                    }
                    if (nbB > 0) {
                        const int bsB = K - nbB;
#pragma nounroll
                        for (int v = 0; v < 32; ++v) {
                            if (64 * (v + 1) <= bsB) U_UK[32 + v] = 0;
                            else {
                                const int64 bv = v_i32_ld_tnsr_b((int5){64 * v, tb_idx, 0, 0, 0}, buf_uk);
                                U_UK[32 + v] = (64 * v >= bsB) ? bv : v_i32_sel_geq_i32_b(lane + 64 * v, bsB, bv, 0);
                            }
                        }
                    }

                    int64 kra = K, krb = K, tba = 0, tbb = 0;
                    const int64 z0 = 0;
                    int64 wa0 = 0, wa1 = 0, wb0 = 0, wb1 = 0;
                    PL[WIN_A + 2] = z0; PL[WIN_A + 3] = z0;
                    PL[WIN_B + 2] = z0; PL[WIN_B + 3] = z0;
                    PL[CAND_A + 0] = -1; PL[CAND_A + 1] = -1;
                    PL[CAND_A + 2] = (n_buf > 0) ? -1 : 0; PL[CAND_A + 3] = (n_pool > 0) ? -1 : 0;
                    PL[CAND_B + 0] = -1; PL[CAND_B + 1] = -1;
                    PL[CAND_B + 2] = (nbB > 0) ? -1 : 0; PL[CAND_B + 3] = (npB > 0) ? -1 : 0;

#pragma nounroll
                    for (int n = 3; n >= 0; --n) {
                        const uchar256 at = (lid8 & 0x3C) + (unsigned char)n;
                        const uchar256 on = at | 0x80;
                        const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, at);
                        const uchar256 B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, at);
                        const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, at);
                        const uchar256 B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, at);

#pragma nounroll
                        for (int _ri = 0; _ri < 2; ++_ri) {
                            const int _row = (_ri == 0) ? t : tb_idx;
                            const int _nb  = (_ri == 0) ? n_buf : nbB;
                            const int _np  = (_ri == 0) ? n_pool : npB;
                            const int _bo  = (_ri == 0) ? 0 : 32;
                            const int _db  = (_ri == 0) ? 0 : PLB;
                            BUILD_PL_ROW(_row, _nb, _np, _bo, PL, _db);
                        }

                        int64 ka0 = PL[CAND_A + 0], ka1 = PL[CAND_A + 1], ka2 = PL[CAND_A + 2], ka3 = PL[CAND_A + 3];
                        int64 kb0 = PL[CAND_B + 0], kb1 = PL[CAND_B + 1], kb2 = PL[CAND_B + 2], kb3 = PL[CAND_B + 3];
#pragma nounroll
                        for (int b = 7; b >= 0; --b) {
                            const int ab = 4 * b;
                            const int64 xa0 = ka0 & PL[ab + 0],   xb0 = kb0 & PL[PLB + ab + 0];
                            const int64 xa1 = ka1 & PL[ab + 1],   xb1 = kb1 & PL[PLB + ab + 1];
                            const int64 xa2 = ka2 & PL[ab + 2],   xb2 = kb2 & PL[PLB + ab + 2];
                            const int64 xa3 = ka3 & PL[ab + 3],   xb3 = kb3 & PL[PLB + ab + 3];
                            const uchar256 pa0 = v_i32_popcnt_b(xa0, SW_COUNT_ONES, z_u8);
                            const uchar256 pb0 = v_i32_popcnt_b(xb0, SW_COUNT_ONES, z_u8);
                            const uchar256 pa1 = v_i32_popcnt_b(xa1, SW_COUNT_ONES, z_u8);
                            const uchar256 pb1 = v_i32_popcnt_b(xb1, SW_COUNT_ONES, z_u8);
                            const uchar256 pa2 = v_i32_popcnt_b(xa2, SW_COUNT_ONES, z_u8);
                            const uchar256 pb2 = v_i32_popcnt_b(xb2, SW_COUNT_ONES, z_u8);
                            const uchar256 pa3 = v_i32_popcnt_b(xa3, SW_COUNT_ONES, z_u8);
                            const uchar256 pb3 = v_i32_popcnt_b(xb3, SW_COUNT_ONES, z_u8);
                            int64 ha = (*(const int64*)&pa0 + *(const int64*)&pa1) + (*(const int64*)&pa2 + *(const int64*)&pa3);
                            int64 hb = (*(const int64*)&pb0 + *(const int64*)&pb1) + (*(const int64*)&pb2 + *(const int64*)&pb3);
                            REDUCE64_PAIR(ha, hb);
                            const int64 inva = v_i32_sel_geq_i32_b(ha, kra, 0, -1);
                            const int64 invb = v_i32_sel_geq_i32_b(hb, krb, 0, -1);
                            wa0 = wa0 | (xa0 & inva); wb0 = wb0 | (xb0 & invb);
                            wa1 = wa1 | (xa1 & inva); wb1 = wb1 | (xb1 & invb);
                            PL[WIN_A + 2] = PL[WIN_A + 2] | (xa2 & inva);
                            PL[WIN_B + 2] = PL[WIN_B + 2] | (xb2 & invb);
                            PL[WIN_A + 3] = PL[WIN_A + 3] | (xa3 & inva);
                            PL[WIN_B + 3] = PL[WIN_B + 3] | (xb3 & invb);
                            ka0 = v_i32_sel_geq_i32_b(ha, kra, xa0, ka0 ^ xa0);
                            kb0 = v_i32_sel_geq_i32_b(hb, krb, xb0, kb0 ^ xb0);
                            ka1 = v_i32_sel_geq_i32_b(ha, kra, xa1, ka1 ^ xa1);
                            kb1 = v_i32_sel_geq_i32_b(hb, krb, xb1, kb1 ^ xb1);
                            ka2 = v_i32_sel_geq_i32_b(ha, kra, xa2, ka2 ^ xa2);
                            kb2 = v_i32_sel_geq_i32_b(hb, krb, xb2, kb2 ^ xb2);
                            ka3 = v_i32_sel_geq_i32_b(ha, kra, xa3, ka3 ^ xa3);
                            kb3 = v_i32_sel_geq_i32_b(hb, krb, xb3, kb3 ^ xb3);
                            const int bitv = (int)(1u << (8 * n + b));
                            tba = v_i32_sel_geq_i32_b(ha, kra, tba | bitv, tba);
                            tbb = v_i32_sel_geq_i32_b(hb, krb, tbb | bitv, tbb);
                            kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                            krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                        }
                        PL[CAND_A + 0] = ka0; PL[CAND_A + 1] = ka1; PL[CAND_A + 2] = ka2; PL[CAND_A + 3] = ka3;
                        PL[CAND_B + 0] = kb0; PL[CAND_B + 1] = kb1; PL[CAND_B + 2] = kb2; PL[CAND_B + 3] = kb3;
                    }
                    PL[WIN_A + 0] = wa0; PL[WIN_A + 1] = wa1;
                    PL[WIN_B + 0] = wb0; PL[WIN_B + 1] = wb1;

                    int64 ata = 0, atb = 0;
                    int64 ca0, ca1, cb0, cb1, ca, cb;
                    {
                        const uchar256 pa0 = v_i32_popcnt_b(PL[CAND_A + 0], SW_COUNT_ONES, z_u8);
                        const uchar256 pa1 = v_i32_popcnt_b(PL[CAND_A + 1], SW_COUNT_ONES, z_u8);
                        const uchar256 pb0 = v_i32_popcnt_b(PL[CAND_B + 0], SW_COUNT_ONES, z_u8);
                        const uchar256 pb1 = v_i32_popcnt_b(PL[CAND_B + 1], SW_COUNT_ONES, z_u8);
                        int64 ha = *(const int64*)&pa0 + *(const int64*)&pa1;
                        int64 hb = *(const int64*)&pb0 + *(const int64*)&pb1;
                        REDUCE64_PAIR(ha, hb);
                        const int64 ga = v_i32_sel_geq_i32_b(ha, kra, -1, 0);
                        const int64 gb = v_i32_sel_geq_i32_b(hb, krb, -1, 0);
                        ata = v_i32_sel_geq_i32_b(ha, kra, 0, 4096);
                        atb = v_i32_sel_geq_i32_b(hb, krb, 0, 4096);
                        ca0 = v_i32_sel_eq_i32_b(ga, -1, PL[CAND_A + 0], PL[CAND_A + 2]);
                        ca1 = v_i32_sel_eq_i32_b(ga, -1, PL[CAND_A + 1], PL[CAND_A + 3]);
                        cb0 = v_i32_sel_eq_i32_b(gb, -1, PL[CAND_B + 0], PL[CAND_B + 2]);
                        cb1 = v_i32_sel_eq_i32_b(gb, -1, PL[CAND_B + 1], PL[CAND_B + 3]);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }
                    {
                        const uchar256 pa = v_i32_popcnt_b(ca0, SW_COUNT_ONES, z_u8);
                        const uchar256 pb = v_i32_popcnt_b(cb0, SW_COUNT_ONES, z_u8);
                        int64 ha = *(const int64*)&pa, hb = *(const int64*)&pb;
                        REDUCE64_PAIR(ha, hb);
                        ata = v_i32_sel_geq_i32_b(ha, kra, ata, ata | 2048);
                        atb = v_i32_sel_geq_i32_b(hb, krb, atb, atb | 2048);
                        ca  = v_i32_sel_geq_i32_b(ha, kra, ca0, ca1);
                        cb  = v_i32_sel_geq_i32_b(hb, krb, cb0, cb1);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }
#pragma nounroll
                    for (int b = 10; b >= 0; --b) {
                        const int64 zm = (b >= 6) ? (int64)TB_MASK5[b - 6]
                                                  : v_i32_sel_eq_i32_b(lane & (1 << b), 0, -1, 0);
                        const int64 xa = ca & zm, xb = cb & zm;
                        const uchar256 pa = v_i32_popcnt_b(xa, SW_COUNT_ONES, z_u8);
                        const uchar256 pb = v_i32_popcnt_b(xb, SW_COUNT_ONES, z_u8);
                        int64 ha = *(const int64*)&pa, hb = *(const int64*)&pb;
                        REDUCE64_PAIR(ha, hb);
                        const int bit = 1 << b;
                        ata = v_i32_sel_geq_i32_b(ha, kra, ata, ata | bit);
                        atb = v_i32_sel_geq_i32_b(hb, krb, atb, atb | bit);
                        ca  = v_i32_sel_geq_i32_b(ha, kra, xa, ca ^ xa);
                        cb  = v_i32_sel_geq_i32_b(hb, krb, xb, cb ^ xb);
                        kra = v_i32_sel_geq_i32_b(ha, kra, kra, kra - ha);
                        krb = v_i32_sel_geq_i32_b(hb, krb, krb, krb - hb);
                    }

#pragma nounroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const int r_row = (ri == 0) ? t : tb_idx;
                        const int wb_off = (ri == 0) ? WIN_A : WIN_B;
                        const int cb_off = (ri == 0) ? CAND_A : CAND_B;
                        const int64 atv = (ri == 0) ? ata : atb;
#pragma nounroll
                        for (int g = 0; g < 4; ++g) {
                            TRANSPOSE_STORE_MBM(PL[wb_off + g] | (PL[cb_off + g] & UPTO(atv, g)), g, r_row);
                        }
                    }
                    v_i32_st_tnsr((int5){0, t,      0, 0, 0}, meta, pack_meta_vec(lane, tba, K, 0, tot_pass, m_cnt + 1, 1));
                    v_i32_st_tnsr((int5){0, tb_idx, 0, 0, 0}, meta, pack_meta_vec(lane, tbb, K, 0, tpB,      mcB + 1,   1));
                    pair_step = 0;
                    blk += 48;
                    continue;
                }
            }

            // SINGLE-ROW FALLBACK MERGE PATH
            if (pc > 0) {
                if (k_base + 4095 <= p) {
#pragma nounroll
                    for (int v = 0; v < 64; ++v) {
                        U_UK[v] = v_i32_ld_tnsr_b((int5){64 * v, t, 0, 0, 0}, tile_uk);
                    }
                } else {
                    const int64 z = 0;
#pragma nounroll
                    for (int v = 0; v < 64; ++v) {
                        U_UK[v] = (k_base + 64 * v > p) ? z : v_i32_ld_tnsr_b((int5){64 * v, t, 0, 0, 0}, tile_uk);
                    }
                }
            } else {
                const int64 z = 0;
#pragma nounroll
                for (int v = 0; v < 64; ++v) U_UK[v] = z;
            }
            if (n_buf > 0) {
                const int buf_start = K - n_buf;
#pragma nounroll
                for (int v = 0; v < 32; ++v) {
                    if (64 * (v + 1) <= buf_start) U_UK[64 + v] = 0;
                    else {
                        const int64 bv = v_i32_ld_tnsr_b((int5){64 * v, t, 0, 0, 0}, buf_uk);
                        U_UK[64 + v] = (64 * v >= buf_start) ? bv : v_i32_sel_geq_i32_b(lane + 64 * v, buf_start, bv, 0);
                    }
                }
            }
            if (n_pool > 0) {
#pragma nounroll
                for (int v = 0; v < 32; ++v) {
                    if (64 * v >= n_pool) U_UK[96 + v] = 0;
                    else {
                        const int64 pv = v_i32_ld_tnsr_b((int5){64 * v, t, 0, 0, 0}, pool_uk);
                        U_UK[96 + v] = (64 * (v + 1) <= n_pool) ? pv : v_i32_sel_less_i32_b(lane + 64 * v, n_pool, pv, 0);
                    }
                }
            }

            int64 out_tb = 0;
            int out_np = K;
            if (n_total <= K) {
                out_np = n_total;
#pragma nounroll
                for (int g = 0; g < 4; ++g) {
                    if ((g == 2 && n_buf == 0) || (g == 3 && n_pool == 0)) {
                        PL[g] = 0;
                        continue;
                    }
                    int64 x = 0;
#pragma nounroll
                    for (int j = 0; j < 32; ++j) {
                        x |= v_i32_sel_eq_i32_b(U_UK[32 * g + j], 0, 0, (int)(1u << j));
                    }
                    PL[g] = x;
                }
            } else {
                int64 kr = K, tb = 0;
                int64 w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                PL[CAND + 0] = -1; PL[CAND + 1] = -1;
                PL[CAND + 2] = (n_buf > 0) ? -1 : 0;
                PL[CAND + 3] = (n_pool > 0) ? -1 : 0;

#pragma nounroll
                for (int n = 3; n >= 0; --n) {
                    const uchar256 at = (lid8 & 0x3C) + (unsigned char)n;
                    const uchar256 on = at | 0x80;
                    const uchar256 B0 = v_u8_sel_eq_u8_b(lid8 & 3, 0, on, at);
                    const uchar256 B1 = v_u8_sel_eq_u8_b(lid8 & 3, 1, on, at);
                    const uchar256 B2 = v_u8_sel_eq_u8_b(lid8 & 3, 2, on, at);
                    const uchar256 B3 = v_u8_sel_eq_u8_b(lid8 & 3, 3, on, at);
#pragma nounroll
                    for (int g = 0; g < 4; ++g) {
                        if ((g == 2 && n_buf == 0) || (g == 3 && n_pool == 0)) {
                            const int64 z = 0;
#pragma nounroll
                            for (int k = 0; k < 32; k += 4) PL[k + g] = z;
                            continue;
                        }
#pragma nounroll
                        for (int r = 0; r < 8; ++r) {
                            const int base = 32 * g + r;
                            const int64 s0 = U_UK[base];      const int64 s1 = U_UK[base + 8];
                            const int64 s2 = U_UK[base + 16]; const int64 s3 = U_UK[base + 24];
                            uchar256 w = 0;
                            w = v_u8_shuffle_b(*(const uchar256*)&s0, B0, 0, w);
                            w = v_u8_shuffle_b(*(const uchar256*)&s1, B1, 0, w);
                            w = v_u8_shuffle_b(*(const uchar256*)&s2, B2, 0, w);
                            w = v_u8_shuffle_b(*(const uchar256*)&s3, B3, 0, w);
                            PL[40 + r] = *(const int64*)&w;
                        }
                        int64 vb0 = PL[40], vb1 = PL[41], vb2 = PL[42], vb3 = PL[43];
                        int64 vb4 = PL[44], vb5 = PL[45], vb6 = PL[46], vb7 = PL[47];
                        BITPLANES_SWAPB_STORE(PL, 0, g);
                    }
                    int64 k0 = PL[CAND + 0], k1 = PL[CAND + 1], k2 = PL[CAND + 2], k3 = PL[CAND + 3];
#pragma nounroll
                    for (int b = 7; b >= 0; --b) {
                        const int at_b = 4 * b;
                        const int64 x0 = k0 & PL[at_b + 0];
                        const int64 x1 = k1 & PL[at_b + 1];
                        const int64 x2 = k2 & PL[at_b + 2];
                        const int64 x3 = k3 & PL[at_b + 3];
                        const int64 h = TALLY4(x0, x1, x2, x3);
                        const int64 inv = v_i32_sel_geq_i32_b(h, kr, 0, -1);
                        w0 |= x0 & inv; w1 |= x1 & inv; w2 |= x2 & inv; w3 |= x3 & inv;
                        k0 = v_i32_sel_geq_i32_b(h, kr, x0, k0 ^ x0);
                        k1 = v_i32_sel_geq_i32_b(h, kr, x1, k1 ^ x1);
                        k2 = v_i32_sel_geq_i32_b(h, kr, x2, k2 ^ x2);
                        k3 = v_i32_sel_geq_i32_b(h, kr, x3, k3 ^ x3);
                        tb = v_i32_sel_geq_i32_b(h, kr, tb | (int)(1u << (8 * n + b)), tb);
                        kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                    }
                    PL[CAND + 0] = k0; PL[CAND + 1] = k1; PL[CAND + 2] = k2; PL[CAND + 3] = k3;
                }

                int64 at = 0, c0, c1, c_one;
                {
                    const int64 h = TALLY2(PL[CAND + 0], PL[CAND + 1]);
                    const int64 go_lo = v_i32_sel_geq_i32_b(h, kr, -1, 0);
                    at = v_i32_sel_geq_i32_b(h, kr, 0, 4096);
                    c0 = v_i32_sel_eq_i32_b(go_lo, -1, PL[CAND + 0], PL[CAND + 2]);
                    c1 = v_i32_sel_eq_i32_b(go_lo, -1, PL[CAND + 1], PL[CAND + 3]);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
                {
                    const int64 h = TALLY1(c0);
                    at = v_i32_sel_geq_i32_b(h, kr, at, at | 2048);
                    c_one = v_i32_sel_geq_i32_b(h, kr, c0, c1);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
#pragma nounroll
                for (int b = 10; b >= 0; --b) {
                    const int64 zm = (b >= 6) ? (int64)TB_MASK5[b - 6]
                                              : v_i32_sel_eq_i32_b(lane & (1 << b), 0, -1, 0);
                    const int64 x = c_one & zm;
                    const int64 h = TALLY1(x);
                    at = v_i32_sel_geq_i32_b(h, kr, at, at | (1 << b));
                    c_one = v_i32_sel_geq_i32_b(h, kr, x, c_one ^ x);
                    kr = v_i32_sel_geq_i32_b(h, kr, kr, kr - h);
                }
                out_tb = tb;
                PL[0] = w0 | (PL[CAND + 0] & UPTO(at, 0));
                PL[1] = w1 | (PL[CAND + 1] & UPTO(at, 1));
                PL[2] = w2 | (PL[CAND + 2] & UPTO(at, 2));
                PL[3] = w3 | (PL[CAND + 3] & UPTO(at, 3));
            }
#pragma nounroll
            for (int g = 0; g < 4; ++g) {
                TRANSPOSE_STORE_MBM(PL[g], g, t);
            }
            v_i32_st_tnsr((int5){0, t, 0, 0, 0}, meta, pack_meta_vec(lane, out_tb, out_np, 0, tot_pass, m_cnt + 1, 1));
        }
    }
}

#elif defined(STREAM_PACK)
// =================================================================================================
// BUILD 3: dsa_idx_stream_pack (VLM-buffered 2-chunk lockstep aligned merge compaction;
// zero ST_TNSR_SQZ, zero partialStore, zero intra-kernel read-back)
// =================================================================================================

__local__ int64 OLD_PUK[32];
__local__ int64 OLD_PPOS[32];

#define SEL_STEP_PAIR(s_, m_) do { \
    const uchar256 _pa = v_i32_popcnt_b(wa & (m_), SW_COUNT_ONES, z8); \
    const uchar256 _pb = v_i32_popcnt_b(wb & (m_), SW_COUNT_ONES, z8); \
    const int64 _na = *(const int64*)&_pa, _nb = *(const int64*)&_pb; \
    ia = v_i32_sel_less_i32_b(ra, _na, ia, ia + (s_)); \
    ib = v_i32_sel_less_i32_b(rb, _nb, ib, ib + (s_)); \
    wa = v_i32_sel_less_i32_b(ra, _na, wa, v_i32_shr_b(wa, s_)); \
    wb = v_i32_sel_less_i32_b(rb, _nb, wb, v_i32_shr_b(wb, s_)); \
    ra = v_i32_sel_less_i32_b(ra, _na, ra, ra - _na); \
    rb = v_i32_sel_less_i32_b(rb, _nb, rb, rb - _nb); \
} while (0)

#define SELECTED_LANE_PAIR(ra_in_, loA_, hiA_, nloA_, rb_in_, loB_, hiB_, nloB_, outA_, outB_) do { \
    const uchar256 z8 = 0; \
    int64 ra = (ra_in_), rb = (rb_in_); \
    int64 ia = v_i32_sel_less_i32_b(ra, (nloA_), 0, 32); \
    int64 ib = v_i32_sel_less_i32_b(rb, (nloB_), 0, 32); \
    int64 wa = v_i32_sel_less_i32_b(ra, (nloA_), (int)(loA_), (int)(hiA_)); \
    int64 wb = v_i32_sel_less_i32_b(rb, (nloB_), (int)(loB_), (int)(hiB_)); \
    ra = v_i32_sel_less_i32_b(ra, (nloA_), ra, ra - (nloA_)); \
    rb = v_i32_sel_less_i32_b(rb, (nloB_), rb, rb - (nloB_)); \
    SEL_STEP_PAIR(16, 0xFFFF); \
    SEL_STEP_PAIR(8,  0xFF); \
    SEL_STEP_PAIR(4,  0xF); \
    SEL_STEP_PAIR(2,  0x3); \
    outA_ = v_i32_sel_less_i32_b(ra, wa & 1, ia, ia + 1); \
    outB_ = v_i32_sel_less_i32_b(rb, wb & 1, ib, ib + 1); \
} while (0)

// Interleaved dual-vector quarter-word-guarded gather (straight-line VPU overlap of u & p).
#define GATHER2_MASKED(xu_, xp_, index_, lo_, hi_, out_u_, out_p_) do { \
    int64 _p = ((index_) & 7) | 0x80; \
    _p = _p | v_i32_shl_b(_p, 8); \
    _p = _p | v_i32_shl_b(_p, 16); \
    const int64 _q = _p | 0x20202020; \
    const int64 _grp = (index_) >> 4; \
    const int64 _b8 = (index_) & 8; \
    int64 _ou = 0, _op = 0; \
    const unsigned _q0 = (lo_) & 0xFFFFu, _q1 = (lo_) >> 16, _q2 = (hi_) & 0xFFFFu, _q3 = (hi_) >> 16; \
    if (_q0) { \
        const int64 _du = MOVDG_ALLI((xu_), 0, 0, 0, 0), _dp = MOVDG_ALLI((xp_), 0, 0, 0, 0); \
        const int64 _au = v_i32_shuffle_b(_du, *(const uchar256*)&_p, 0, 0); \
        const int64 _ap = v_i32_shuffle_b(_dp, *(const uchar256*)&_p, 0, 0); \
        const int64 _bu = v_i32_shuffle_b(_du, *(const uchar256*)&_q, 0, 0); \
        const int64 _bp = v_i32_shuffle_b(_dp, *(const uchar256*)&_q, 0, 0); \
        _ou = v_i32_sel_eq_i32_b(_grp, 0, v_i32_sel_eq_i32_b(_b8, 0, _au, _bu), _ou); \
        _op = v_i32_sel_eq_i32_b(_grp, 0, v_i32_sel_eq_i32_b(_b8, 0, _ap, _bp), _op); \
    } \
    if (_q1) { \
        const int64 _du = MOVDG_ALLI((xu_), 1, 1, 1, 1), _dp = MOVDG_ALLI((xp_), 1, 1, 1, 1); \
        const int64 _au = v_i32_shuffle_b(_du, *(const uchar256*)&_p, 0, 0); \
        const int64 _ap = v_i32_shuffle_b(_dp, *(const uchar256*)&_p, 0, 0); \
        const int64 _bu = v_i32_shuffle_b(_du, *(const uchar256*)&_q, 0, 0); \
        const int64 _bp = v_i32_shuffle_b(_dp, *(const uchar256*)&_q, 0, 0); \
        _ou = v_i32_sel_eq_i32_b(_grp, 1, v_i32_sel_eq_i32_b(_b8, 0, _au, _bu), _ou); \
        _op = v_i32_sel_eq_i32_b(_grp, 1, v_i32_sel_eq_i32_b(_b8, 0, _ap, _bp), _op); \
    } \
    if (_q2) { \
        const int64 _du = MOVDG_ALLI((xu_), 2, 2, 2, 2), _dp = MOVDG_ALLI((xp_), 2, 2, 2, 2); \
        const int64 _au = v_i32_shuffle_b(_du, *(const uchar256*)&_p, 0, 0); \
        const int64 _ap = v_i32_shuffle_b(_dp, *(const uchar256*)&_p, 0, 0); \
        const int64 _bu = v_i32_shuffle_b(_du, *(const uchar256*)&_q, 0, 0); \
        const int64 _bp = v_i32_shuffle_b(_dp, *(const uchar256*)&_q, 0, 0); \
        _ou = v_i32_sel_eq_i32_b(_grp, 2, v_i32_sel_eq_i32_b(_b8, 0, _au, _bu), _ou); \
        _op = v_i32_sel_eq_i32_b(_grp, 2, v_i32_sel_eq_i32_b(_b8, 0, _ap, _bp), _op); \
    } \
    if (_q3) { \
        const int64 _du = MOVDG_ALLI((xu_), 3, 3, 3, 3), _dp = MOVDG_ALLI((xp_), 3, 3, 3, 3); \
        const int64 _au = v_i32_shuffle_b(_du, *(const uchar256*)&_p, 0, 0); \
        const int64 _ap = v_i32_shuffle_b(_dp, *(const uchar256*)&_p, 0, 0); \
        const int64 _bu = v_i32_shuffle_b(_du, *(const uchar256*)&_q, 0, 0); \
        const int64 _bp = v_i32_shuffle_b(_dp, *(const uchar256*)&_q, 0, 0); \
        _ou = v_i32_sel_eq_i32_b(_grp, 3, v_i32_sel_eq_i32_b(_b8, 0, _au, _bu), _ou); \
        _op = v_i32_sel_eq_i32_b(_grp, 3, v_i32_sel_eq_i32_b(_b8, 0, _ap, _bp), _op); \
    } \
    out_u_ = _ou; out_p_ = _op; \
} while (0)

#define EMIT_POOL_PAIR(ru_, rp_, cpc_) do { \
    v_uk  = v_i32_sel_geq_i32_b(lane, nbuf, (ru_), v_uk); \
    v_pos = v_i32_sel_geq_i32_b(lane, nbuf, (rp_), v_pos); \
    nbuf += (cpc_); \
    if (nbuf >= 64) { \
        const int5 _oc = {out_r, t, 0, 0, 0}; \
        v_i32_st_tnsr(_oc, pool_uk,  v_uk); \
        v_i32_st_tnsr(_oc, pool_pos, v_pos); \
        if (is_last) v_i32_st_tnsr(_oc, out_pos, v_pos); \
        out_r += 64; nbuf -= 64; v_uk = (ru_); v_pos = (rp_); \
    } \
} while (0)

void main(tensor tile_uk, tensor buf_uk, tensor buf_pos, tensor merge_bm, tensor meta,
          tensor pool_uk, tensor pool_pos, tensor out_pos,
          int K, int k_base, int flags)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int is_first = flags & 1;
    const int is_last = (flags >> 1) & 1;
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int need_merge = s_i32_ld_g(gen_addr((int5){5, t, 0, 0, 0}, meta));
        if (need_merge == 0) {
            if (is_last) {
                for (int r = 0; r < K; r += 256) {
                    int5 c0 = {r, t, 0, 0, 0}, c1 = {r + 64, t, 0, 0, 0}, c2 = {r + 128, t, 0, 0, 0}, c3 = {r + 192, t, 0, 0, 0};
                    const int64 p0 = v_i32_ld_tnsr_b(c0, pool_pos, SW_L0CS);
                    const int64 p1 = v_i32_ld_tnsr_b(c1, pool_pos, SW_L0CS);
                    const int64 p2 = v_i32_ld_tnsr_b(c2, pool_pos, SW_L0CS);
                    const int64 p3 = v_i32_ld_tnsr_b(c3, pool_pos, SW_L0CS);
                    v_i32_st_tnsr(c0, out_pos, p0);
                    v_i32_st_tnsr(c1, out_pos, p1);
                    v_i32_st_tnsr(c2, out_pos, p2);
                    v_i32_st_tnsr(c3, out_pos, p3);
                }
            }
            continue;
        }
        if (need_merge == 2) {
            const int64 z0 = 0, zm1 = -1;
            for (int r = 0; r < K; r += 64) {
                const int5 oc = {r, t, 0, 0, 0};
                v_i32_st_tnsr(oc, pool_uk, z0);
                v_i32_st_tnsr(oc, pool_pos, zm1);
                if (is_last) v_i32_st_tnsr(oc, out_pos, zm1);
            }
            continue;
        }

        const int ng_max = is_first ? 2 : 4;
        for (int gs = 0; gs < ng_max; ++gs) {
            int5 pc0 = {0, gs, t, 0, 0}; prefetch((__global__ void*)gen_addr(pc0, merge_bm));
            pc0[0] = 32; prefetch((__global__ void*)gen_addr(pc0, merge_bm));
        }

        // Pre-load ALL 32 vectors of pool_uk & pool_pos into VLM BEFORE any store to pool!
        if (!is_first) {
            for (int v = 0; v < 32; v += 4) {
                int5 pc = {64 * v, t, 0, 0, 0};
                OLD_PUK[v + 0]  = v_i32_ld_tnsr_b(pc, pool_uk, SW_L0CS);
                OLD_PPOS[v + 0] = v_i32_ld_tnsr_b(pc, pool_pos, SW_L0CS); pc[0] += 64;
                OLD_PUK[v + 1]  = v_i32_ld_tnsr_b(pc, pool_uk, SW_L0CS);
                OLD_PPOS[v + 1] = v_i32_ld_tnsr_b(pc, pool_pos, SW_L0CS); pc[0] += 64;
                OLD_PUK[v + 2]  = v_i32_ld_tnsr_b(pc, pool_uk, SW_L0CS);
                OLD_PPOS[v + 2] = v_i32_ld_tnsr_b(pc, pool_pos, SW_L0CS); pc[0] += 64;
                OLD_PUK[v + 3]  = v_i32_ld_tnsr_b(pc, pool_uk, SW_L0CS);
                OLD_PPOS[v + 3] = v_i32_ld_tnsr_b(pc, pool_pos, SW_L0CS);
            }
        }

        int out_r = 0;
        int nbuf = 0;
        int64 v_uk = 0, v_pos = -1;

        // Groups 0..1: tile_uk + computed global pos (2-chunk lockstep)
#pragma nounroll
        for (int gs = 0; gs < 2 && out_r < K; ++gs) {
#pragma nounroll
            for (int ib = 0; ib < 32 && out_r < K; ib += 8) {
                unsigned w[16];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    int5 wa = {ib + u, gs, t, 0, 0};
                    int5 wb = {32 + ib + u, gs, t, 0, 0};
                    w[2 * u]     = s_u32_ld_g(gen_addr(wa, merge_bm));
                    w[2 * u + 1] = s_u32_ld_g(gen_addr(wb, merge_bm));
                }
                unsigned any = 0u;
#pragma unroll
                for (int u = 0; u < 16; ++u) any |= w[u];
                if (any == 0u) continue;

                int have_p = 0;
                unsigned p_lo = 0u, p_hi = 0u;
                int p_nlo = 0, p_pc = 0, p_base = 0;
                int64 p_uvec = 0;

                for (int u = 0; u < 8 && out_r < K; ++u) {
                    const unsigned wlo = w[2 * u], whi = w[2 * u + 1];
                    if ((wlo | whi) == 0u) continue;
                    const int base = 2048 * gs + 64 * (ib + u);
                    const int nlo = (int)s_u32_popcnt(wlo, SW_COUNT_ONES);
                    const int pc  = nlo + (int)s_u32_popcnt(whi, SW_COUNT_ONES);

                    // Pair two interior chunks (2 <= pc <= 63) in lockstep!
                    if (pc >= 2 && pc < 64) {
                        if (!have_p) {
                            have_p = 1; p_lo = wlo; p_hi = whi; p_nlo = nlo; p_pc = pc; p_base = base;
                            p_uvec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, tile_uk);
                            continue;
                        }
                        const int nbufA = nbuf;
                        const int nbufB = (nbufA + p_pc) & 63;
                        const int64 rankA = (lane - nbufA) & 63;
                        const int64 rankB = (lane - nbufB) & 63;
                        const int64 uvecB = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, tile_uk);
                        int64 srcA, srcB;
                        SELECTED_LANE_PAIR(rankA, p_lo, p_hi, p_nlo, rankB, wlo, whi, nlo, srcA, srcB);
                        const int64 ruA = gather_masked(p_uvec, srcA, p_lo, p_hi);
                        const int64 rpA = srcA + (k_base + p_base);
                        const int64 ruB = gather_masked(uvecB, srcB, wlo, whi);
                        const int64 rpB = srcB + (k_base + base);
                        EMIT_POOL_PAIR(ruA, rpA, p_pc);
                        EMIT_POOL_PAIR(ruB, rpB, pc);
                        have_p = 0;
                        continue;
                    }

                    // Drain pending chunk A before handling pc == 1 or pc == 64
                    if (have_p) {
                        const int64 rankA = (lane - nbuf) & 63;
                        const int64 srcA  = selected_lane_compact(rankA, p_lo, p_hi, p_nlo);
                        const int64 ruA   = gather_masked(p_uvec, srcA, p_lo, p_hi);
                        const int64 rpA   = srcA + (k_base + p_base);
                        EMIT_POOL_PAIR(ruA, rpA, p_pc);
                        have_p = 0;
                    }

                    if (pc == 1) {
                        const int b = (wlo != 0u)
                            ? (int)s_u32_find_first(wlo, SW_FIND_ONE | SW_LSB)
                            : (32 + (int)s_u32_find_first(whi, SW_FIND_ONE | SW_LSB));
                        const int uv = s_i32_ld_g(gen_addr((int5){base + b, t, 0, 0, 0}, tile_uk));
                        v_uk  = v_i32_sel_eq_i32_b(lane, nbuf, uv, v_uk);
                        v_pos = v_i32_sel_eq_i32_b(lane, nbuf, k_base + base + b, v_pos);
                        if (++nbuf == 64) {
                            const int5 oc = {out_r, t, 0, 0, 0};
                            v_i32_st_tnsr(oc, pool_uk, v_uk);
                            v_i32_st_tnsr(oc, pool_pos, v_pos);
                            if (is_last) v_i32_st_tnsr(oc, out_pos, v_pos);
                            out_r += 64; nbuf = 0;
                        }
                        continue;
                    }

                    // pc == 64
                    const int64 uvec = v_i32_ld_tnsr_b((int5){base, t, 0, 0, 0}, tile_uk);
                    if (nbuf == 0) {
                        const int5 oc = {out_r, t, 0, 0, 0};
                        const int64 pv = lane + (k_base + base);
                        v_i32_st_tnsr(oc, pool_uk, uvec);
                        v_i32_st_tnsr(oc, pool_pos, pv);
                        if (is_last) v_i32_st_tnsr(oc, out_pos, pv);
                        out_r += 64;
                    } else {
                        const int64 rank = (lane - nbuf) & 63;
                        const int64 ru   = gather_masked(uvec, rank, 0xFFFFFFFFu, 0xFFFFFFFFu);
                        const int64 rp   = rank + (k_base + base);
                        EMIT_POOL_PAIR(ru, rp, 64);
                    }
                }
                if (have_p && out_r < K) {
                    const int64 rankA = (lane - nbuf) & 63;
                    const int64 srcA  = selected_lane_compact(rankA, p_lo, p_hi, p_nlo);
                    const int64 ruA   = gather_masked(p_uvec, srcA, p_lo, p_hi);
                    const int64 rpA   = srcA + (k_base + p_base);
                    EMIT_POOL_PAIR(ruA, rpA, p_pc);
                }
            }
        }

        // Groups 2..3: buf_uk/buf_pos and VLM OLD_PUK/OLD_PPOS (2-chunk lockstep + dual-vector gather)
        if (!is_first) {
#pragma nounroll
            for (int gs = 2; gs < 4 && out_r < K; ++gs) {
#pragma nounroll
                for (int ib = 0; ib < 32 && out_r < K; ib += 8) {
                    unsigned w[16];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        int5 wa = {ib + u, gs, t, 0, 0};
                        int5 wb = {32 + ib + u, gs, t, 0, 0};
                        w[2 * u]     = s_u32_ld_g(gen_addr(wa, merge_bm));
                        w[2 * u + 1] = s_u32_ld_g(gen_addr(wb, merge_bm));
                    }
                    unsigned any = 0u;
#pragma unroll
                    for (int u = 0; u < 16; ++u) any |= w[u];
                    if (any == 0u) continue;

                    int have_p = 0;
                    unsigned p_lo = 0u, p_hi = 0u;
                    int p_nlo = 0, p_pc = 0;
                    int64 p_uvec = 0, p_pvec = 0;

                    for (int u = 0; u < 8 && out_r < K; ++u) {
                        const unsigned wlo = w[2 * u], whi = w[2 * u + 1];
                        if ((wlo | whi) == 0u) continue;
                        const int chunk = ib + u;
                        const int nlo = (int)s_u32_popcnt(wlo, SW_COUNT_ONES);
                        const int pc  = nlo + (int)s_u32_popcnt(whi, SW_COUNT_ONES);

                        // Pair two interior chunks (2 <= pc <= 63) in lockstep!
                        if (pc >= 2 && pc < 64) {
                            int64 uvec, pvec;
                            if (gs == 2) {
                                const int5 bc = {64 * chunk, t, 0, 0, 0};
                                uvec = v_i32_ld_tnsr_b(bc, buf_uk);
                                pvec = v_i32_ld_tnsr_b(bc, buf_pos);
                            } else {
                                uvec = OLD_PUK[chunk];
                                pvec = OLD_PPOS[chunk];
                            }
                            if (!have_p) {
                                have_p = 1; p_lo = wlo; p_hi = whi; p_nlo = nlo; p_pc = pc;
                                p_uvec = uvec; p_pvec = pvec;
                                continue;
                            }
                            const int nbufA = nbuf;
                            const int nbufB = (nbufA + p_pc) & 63;
                            const int64 rankA = (lane - nbufA) & 63;
                            const int64 rankB = (lane - nbufB) & 63;
                            int64 srcA, srcB, ruA, rpA, ruB, rpB;
                            SELECTED_LANE_PAIR(rankA, p_lo, p_hi, p_nlo, rankB, wlo, whi, nlo, srcA, srcB);
                            GATHER2_MASKED(p_uvec, p_pvec, srcA, p_lo, p_hi, ruA, rpA);
                            GATHER2_MASKED(uvec,   pvec,   srcB, wlo,  whi,  ruB, rpB);
                            EMIT_POOL_PAIR(ruA, rpA, p_pc);
                            EMIT_POOL_PAIR(ruB, rpB, pc);
                            have_p = 0;
                            continue;
                        }

                        // Drain pending chunk A before handling pc == 1 or pc == 64
                        if (have_p) {
                            const int64 rankA = (lane - nbuf) & 63;
                            const int64 srcA  = selected_lane_compact(rankA, p_lo, p_hi, p_nlo);
                            int64 ruA, rpA;
                            GATHER2_MASKED(p_uvec, p_pvec, srcA, p_lo, p_hi, ruA, rpA);
                            EMIT_POOL_PAIR(ruA, rpA, p_pc);
                            have_p = 0;
                        }

                        if (pc == 1) {
                            const int b = (wlo != 0u)
                                ? (int)s_u32_find_first(wlo, SW_FIND_ONE | SW_LSB)
                                : (32 + (int)s_u32_find_first(whi, SW_FIND_ONE | SW_LSB));
                            if (gs == 2) {
                                const int5 bc = {64 * chunk + b, t, 0, 0, 0};
                                const int uv = s_i32_ld_g(gen_addr(bc, buf_uk));
                                const int pv = s_i32_ld_g(gen_addr(bc, buf_pos));
                                v_uk  = v_i32_sel_eq_i32_b(lane, nbuf, uv, v_uk);
                                v_pos = v_i32_sel_eq_i32_b(lane, nbuf, pv, v_pos);
                            } else {
                                const int dg = b >> 4;
                                const int bi = b & 15;
                                const int64 uvec = OLD_PUK[chunk];
                                const int64 pvec = OLD_PPOS[chunk];
                                int64 dgu, dgp;
                                if (dg == 0)      { dgu = MOVDG_ALLI(uvec, 0, 0, 0, 0); dgp = MOVDG_ALLI(pvec, 0, 0, 0, 0); }
                                else if (dg == 1) { dgu = MOVDG_ALLI(uvec, 1, 1, 1, 1); dgp = MOVDG_ALLI(pvec, 1, 1, 1, 1); }
                                else if (dg == 2) { dgu = MOVDG_ALLI(uvec, 2, 2, 2, 2); dgp = MOVDG_ALLI(pvec, 2, 2, 2, 2); }
                                else              { dgu = MOVDG_ALLI(uvec, 3, 3, 3, 3); dgp = MOVDG_ALLI(pvec, 3, 3, 3, 3); }
                                v_uk  = v_i32_sel_eq_i32_b(lane, nbuf, SHUF_LANE(dgu, bi), v_uk);
                                v_pos = v_i32_sel_eq_i32_b(lane, nbuf, SHUF_LANE(dgp, bi), v_pos);
                            }
                            if (++nbuf == 64) {
                                const int5 oc = {out_r, t, 0, 0, 0};
                                v_i32_st_tnsr(oc, pool_uk, v_uk);
                                v_i32_st_tnsr(oc, pool_pos, v_pos);
                                if (is_last) v_i32_st_tnsr(oc, out_pos, v_pos);
                                out_r += 64; nbuf = 0;
                            }
                            continue;
                        }

                        // pc == 64
                        int64 uvec, pvec;
                        if (gs == 2) {
                            const int5 bc = {64 * chunk, t, 0, 0, 0};
                            uvec = v_i32_ld_tnsr_b(bc, buf_uk);
                            pvec = v_i32_ld_tnsr_b(bc, buf_pos);
                        } else {
                            uvec = OLD_PUK[chunk];
                            pvec = OLD_PPOS[chunk];
                        }
                        if (nbuf == 0) {
                            const int5 oc = {out_r, t, 0, 0, 0};
                            v_i32_st_tnsr(oc, pool_uk, uvec);
                            v_i32_st_tnsr(oc, pool_pos, pvec);
                            if (is_last) v_i32_st_tnsr(oc, out_pos, pvec);
                            out_r += 64;
                        } else {
                            const int64 rank = (lane - nbuf) & 63;
                            int64 ru, rp;
                            GATHER2_MASKED(uvec, pvec, rank, 0xFFFFFFFFu, 0xFFFFFFFFu, ru, rp);
                            EMIT_POOL_PAIR(ru, rp, 64);
                        }
                    }
                    if (have_p && out_r < K) {
                        const int64 rankA = (lane - nbuf) & 63;
                        const int64 srcA  = selected_lane_compact(rankA, p_lo, p_hi, p_nlo);
                        int64 ruA, rpA;
                        GATHER2_MASKED(p_uvec, p_pvec, srcA, p_lo, p_hi, ruA, rpA);
                        EMIT_POOL_PAIR(ruA, rpA, p_pc);
                    }
                }
            }
        }

        // Tail padding for n_keep < K (early causal rows only)
        if (nbuf > 0 && out_r < K) {
            const int5 oc = {out_r, t, 0, 0, 0};
            const int64 su = v_i32_sel_less_i32_b(lane, nbuf, v_uk, 0);
            const int64 sp = v_i32_sel_less_i32_b(lane, nbuf, v_pos, -1);
            v_i32_st_tnsr(oc, pool_uk, su);
            v_i32_st_tnsr(oc, pool_pos, sp);
            if (is_last) v_i32_st_tnsr(oc, out_pos, sp);
            out_r += 64;
        }
        const int64 z0 = 0, zm1 = -1;
        for (; out_r < K; out_r += 64) {
            const int5 oc = {out_r, t, 0, 0, 0};
            v_i32_st_tnsr(oc, pool_uk, z0);
            v_i32_st_tnsr(oc, pool_pos, zm1);
            if (is_last) v_i32_st_tnsr(oc, out_pos, zm1);
        }
    }
}
#undef EMIT_POOL_PAIR
#undef GATHER2_MASKED
#undef SELECTED_LANE_PAIR
#undef SEL_STEP_PAIR
#endif
