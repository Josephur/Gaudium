// gaudium_mg_attn_prep: Muse Glimmer Q/K weightless RMSNorm, Q * qk_scale_factor (3.87),
// conditional half-split RoPE (sliding layers only; NoPE when use_rope == 0), and K/V scatter.
// V rows are scattered into interleaved 128-row order matching mg_softmax / mg_online_softmax:
//   vpos(slot) = (slot & ~127) | ((slot & 63) << 1) | ((slot >> 6) & 1)
// in0 q bf16 {4096, T}, in1 kv bf16 {512, T} (packed k[0..256] || v[256..512] per row), in2 cursor i32 {1},
// in3 rope_c bf16 {128, MAX_CTX}, in4 rope_s bf16 {128, MAX_CTX},
// out0 q_out bf16 {128, 16*T, 2} (T=1,16), {128, 1024, 2, 4} (T=256 SWA), {128, 512, 2, 8} (T=256 global),
//   or {128, 1024, 2, 8} (T=512 SWA & global),
// out1 k_cache bf16 {128, SWA_RING, 2} (ring > 0) or {128, 16384, 2, 64} (ring == 0),
// out2 v_cache bf16 {128, SWA_RING, 2} (ring > 0) or {128, 8192, 2, 128} (ring == 0).
// -DVPAIR: v_cache bf16 {256, 4096, pages} (or {256, SWA_RING}): both KV heads of a token side by side, the tokens in order.
// -DVPAIR -DV8: v_cache fp8 of the same shape, V vs with vs = sc[sidx], token k of a 256-row block in row 2 (k & 127) + (k >> 7): the
//   order of the FP8 weights of attn_softmax8. The page and ring value products read it as it is stored. One more input, in5 sc f32 {64}
//   (the layer's scale slots; the outputs follow), and one more scalar, sidx. vs is the layer's power of two that no V passes 240 with.
// -DK8 with V8: normalized keys times 16 and queries times 1/16 of the score scale.
// Both are bounded by 16 sqrt(128) before rounding. Store just one 128-channel head per write.
// -DTREE: the rows of a drafted block, which need not stand one behind the other. One more input behind the others, rows i32 {32}: row t is
//   rotated for the place cursor + rows[t] (rows[16 + t] belongs to attn_softmax8). Its key and value go to slot cursor + t as ever.
// index space {T}. scalars: T, eps_bits, qk_scale_bits, use_rope, ring (0=chunked 1M global, >0=SWA ring size).
// The sums of the squares of four heads share one reduction, and the rotation is two BF16 products and their sum, with the bits of the
// F32 products rounded to BF16.
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define DG(a_, s0, s1, s2, s3) v_f32_mov_dual_group_all_b((a_), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (a_))
#define LDF(t_, c_) v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){(c_), t, 0, 0, 0}), t_))
// the sum of the squares of one head, its even and odd channels added pairwise (the products are exact)
#define SQ(f_) v_f32_mac_b(f_.v2, f_.v2, v_f32_mul_b(f_.v1, f_.v1))
#define FOLD1(a_, f_) a_ = SQ(f_); a_ = a_ + DG(a_, 1, 2, 3, 0);
// The sums of the squares of four heads in one vector, in two steps. SUMA: one head, its 16-lane groups added to their neighbours.
#define SUMA(i_, t_, c_) { const float128 _f = LDF(t_, c_); FOLD1(a##i_, _f) }
// SUMB: r_ holds in its groups 0 / 1 the first and the third head (lanes 0-7 and 8-15), in groups 2 / 3 the second and the fourth;
// the even group of a pair adds the 16-lane groups as (0+1)+(2+3), the odd one as (1+2)+(3+0).
#define SUMB(r_, a_, b_, c_, d_) float64 r_; { \
    const float64 _b0 = v_f32_mov_dual_group_all_b(b_, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), a_) \
                      + v_f32_mov_dual_group_all_b(a_, 0xFFFFFFFF, 2, 3, 0, 0, MkWrA(0b11, 0b11, 0, 0), b_); \
    const float64 _b1 = v_f32_mov_dual_group_all_b(d_, 0xFFFFFFFF, 0, 0, 0, 1, MkWrA(0, 0, 0b11, 0b11), c_) \
                      + v_f32_mov_dual_group_all_b(c_, 0xFFFFFFFF, 2, 3, 0, 0, MkWrA(0b11, 0b11, 0, 0), d_); \
    r_ = v_f32_shuffle_b(_b1, PLO, 0, _b0) + v_f32_shuffle_b(_b0, PHI, 0, _b1); \
    r_ = r_ + v_f32_shuffle_b(r_, P4, 0, r_); r_ = r_ + v_f32_shuffle_b(r_, P2, 0, r_); r_ = r_ + v_f32_shuffle_b(r_, P1, 0, r_); }
#define SCALE(r_) rsqrt_pos(v_f32_mac_b((r_), inv128, eps_v))
// 1 / sqrt(x) for a positive finite x: the bits of v_rsqrt_f32 without its cases for 0, infinity and NaN. x = m 4^h with m in [1, 4):
// a quadratic from the function table gives 1 / sqrt(m), and h leaves the exponent (the shift keeps e / 2 rounded down in bits 23 and up).
static inline float64 rsqrt_pos(const float64 x)
{
    const int64 e = v_f32_extract_exp_b(x);
    const float64 m = v_f32_form_fp_num_ie_b((char256)(e & 1), x, x, SW_EXP_IS_NUM | SW_ADD_BIAS, 0, 1, 0);
    const uint64_float64_pair_t at = v_f32_get_lut_entry_and_interval_start_b(m, 16, e_func_variant_sqrt_rsqrt << 13, (uint64_float64_pair_t){0}, 1, 0);
    const float64 d = m - at.v2;
    const float64 c0 = v_f32_lookup_1c(at.v1, e_fp32_rsqrt, SW_BV32, 0, 1, 0);
    const float64_pair_t c = v_f32_lookup_2c(at.v1, e_fp32_rsqrt, SW_BV32, (float64_pair_t){0}, 1, 0);
    const float64 y = v_f32_mac_b(v_f32_mac_b(c.v2, d, c.v1, 0, 1, 0), d, c0, 0, 1, 0);
    const int64 r = *(const int64*)&y - ((e << 22) & (int)0xff800000);
    return *(const float64*)&r;
}
// one head: bf16(x * s), times the query scale, rotated
#define ROT(x_) (v_bf16_add_b(v_bf16_mul_b((x_), cb), v_bf16_mul_b(v_bf16_mov_dual_group_all_b((x_), 0xFFFFFFFF, 2, 3, 0, 1, WRA, (x_)), sb)))
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
__local__ float64 S[10];

void main(
    tensor q, tensor kv, tensor cursor, tensor rope_c, tensor rope_s,
#ifdef V8
    tensor sc,
#endif
#ifdef TREE
    tensor rows,
#endif
    tensor q_out, tensor k_cache, tensor v_cache,
    int T, int eps_bits, int qk_scale_bits, int use_rope, int ring
#ifdef V8
    , int sidx
#endif
    )
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15;
    const uchar256 P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    // PLO: lanes 8-15 of a group take lanes 0-7, PHI: lanes 0-7 take lanes 8-15; the others keep the income
    const uchar256 PLO = (l16 & 7) | ((l16 & 8) << 4), PHI = (l16 & 7) | (((l16 ^ 8) & 8) << 4) | 0x20;
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const float eps = *(float*)&eps_bits;
    const float64 eps_v = eps;
    const float qk = *(float*)&qk_scale_bits;
    const float inv128 = 1.0f / 128.0f;
    const bfloat128 rsign = v_bf16_sel_less_i16_b((short128)read_lane_id_2b_b(), (short128)64, (bfloat128)-1.0f, (bfloat128)1.0f);
#ifdef V8
    float128 vs2; vs2.v1 = s_f32_ld_g((__global__ float*)gen_addr(((int5){sidx, 0, 0, 0, 0}), sc)); vs2.v2 = vs2.v1;
    const bfloat128 vs = v_convert_f32_to_bf16_all_b(vs2);
#endif
    const int subT = (T == 512) ? 64 : ((T == 256) ? ((ring > 0) ? 64 : 32) : T);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int pos = p0 + t;
        const int k_ch = (ring > 0) ? 0 : (pos >> 14);
        const int k_slot = (ring > 0) ? (pos % ring) : (pos & 16383);
#ifdef VPAIR
        const int v_page = (ring > 0) ? 0 : (pos >> 12);
        const int v_slot = (ring > 0) ? k_slot : (pos & 4095);
#else
        const int v_ch = (ring > 0) ? 0 : (pos >> 13);
        const int v_slot = (ring > 0) ? k_slot : (pos & 8191);
        const int vp = (v_slot & ~127) | ((v_slot & 63) << 1) | ((v_slot >> 6) & 1);
#endif
        const int sub = (T == 512) ? (t >> 6) : ((T == 256) ? ((ring > 0) ? (t >> 6) : (t >> 5)) : 0);
        const int lt = (T == 512) ? (t & 63) : ((T == 256) ? ((ring > 0) ? (t & 63) : (t & 31)) : t);

        // the sums of all 34 heads: S[0] the keys (S[1] is not used), S[2 + g] query heads 4 g .. 4 g + 3
        float64 a0, a1, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        SUMA(0, kv, 0) SUMA(1, kv, 128)
#pragma nounroll
        for (int u = 0; u < 4; ++u) {
            SUMB(ra, a0, a1, a2, a3) SUMB(rb, a4, a5, a6, a7)
            S[2 * u] = ra; S[2 * u + 1] = rb;
            SUMA(0, q, u * 1024) SUMA(1, q, u * 1024 + 128) SUMA(2, q, u * 1024 + 256) SUMA(3, q, u * 1024 + 384)
            SUMA(4, q, u * 1024 + 512) SUMA(5, q, u * 1024 + 640) SUMA(6, q, u * 1024 + 768) SUMA(7, q, u * 1024 + 896)
        }
        SUMB(ra, a0, a1, a2, a3) SUMB(rb, a4, a5, a6, a7)
        S[8] = ra; S[9] = rb;
#pragma nounroll
        for (int u = 0; u < 10; u += 5) {
            float64 s0 = S[u], s1 = S[u + 1], s2 = S[u + 2], s3 = S[u + 3], s4 = S[u + 4];
            s0 = SCALE(s0); s1 = SCALE(s1); s2 = SCALE(s2); s3 = SCALE(s3); s4 = SCALE(s4);
            S[u] = s0; S[u + 1] = s1; S[u + 2] = s2; S[u + 3] = s3; S[u + 4] = s4;
        }
        const float64 rk = S[0];
        bfloat128 cb = 0.f, sb = 0.f;
        if (use_rope) {
#ifdef TREE
            const int place = p0 + s_i32_ld_g((__global__ int*)gen_addr(((int5){t, 0, 0, 0, 0}), rows));
#else
            const int place = pos;
#endif
            cb = v_bf16_ld_tnsr_b(((int5){0, place, 0, 0, 0}), rope_c);
            sb = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){0, place, 0, 0, 0}), rope_s), rsign);
        }
#define NORM(i_, s_) float128 f##i_ = v_convert_bf16_to_f32_all_b(x##i_); f##i_ = v_f32_mul_x2_b(f##i_, s_, s_); \
            bfloat128 n##i_ = v_convert_f32_to_bf16_all_b(f##i_);
#define QK(i_) f##i_ = v_convert_bf16_to_f32_all_b(n##i_); f##i_ = v_f32_mul_x2_b(f##i_, qk, qk); n##i_ = v_convert_f32_to_bf16_all_b(f##i_);
#define HEADS4(r_, a_, b_, c_, d_) const float64 xz##a_ = DG(r_, 0, 1, 0, 1), yw##a_ = DG(r_, 2, 3, 2, 3); \
            const float64 s##a_ = v_f32_shuffle_b(xz##a_, PLO, 0, xz##a_), s##c_ = v_f32_shuffle_b(xz##a_, PHI, 0, xz##a_); \
            const float64 s##b_ = v_f32_shuffle_b(yw##a_, PLO, 0, yw##a_), s##d_ = v_f32_shuffle_b(yw##a_, PHI, 0, yw##a_);
#define QLD(i_) const bfloat128 x##i_ = v_bf16_ld_tnsr_b(((int5){u * 512 + 128 * i_, t, 0, 0, 0}), q);
#ifdef K8
#define ST8(at_, dst_, x_) { bfloat256 pair; pair.v1 = x_; pair.v2 = pair.v1; \
    v_f8_st_tnsr_partial(at_, dst_, convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP), 127, 0); }
#define QST(i_) ST8(((int5){0, ((4 * u + i_) & 15) * subT + lt, u >> 2, sub, 0}), q_out, n##i_)
#else
#define QST(i_) v_bf16_st_tnsr(((int5){0, ((4 * u + i_) & 15) * subT + lt, u >> 2, sub, 0}), q_out, n##i_);
#endif
#define EACH8(m_) m_(0) m_(1) m_(2) m_(3) m_(4) m_(5) m_(6) m_(7)
#define NORMS(i_) NORM(i_, s##i_)
#define ROTS(i_) n##i_ = ROT(n##i_);
#define QROW(rot_) \
        _Pragma("nounroll") for (int u = 0; u < 8; u += 2) { \
            const float64 ra = S[u + 2], rb = S[u + 3]; \
            EACH8(QLD) \
            HEADS4(ra, 0, 1, 2, 3) HEADS4(rb, 4, 5, 6, 7) \
            EACH8(NORMS) EACH8(QK) \
            if (rot_) { EACH8(ROTS) } \
            EACH8(QST) \
        }
        if (use_rope) { QROW(1) } else { QROW(0) }
        {
            const bfloat128 x0 = v_bf16_ld_tnsr_b(((int5){0, t, 0, 0, 0}), kv), x1 = v_bf16_ld_tnsr_b(((int5){128, t, 0, 0, 0}), kv);
            HEADS4(rk, 0, 1, 2, 3)
            NORM(0, s0) NORM(1, s1)
            if (use_rope) { n0 = ROT(n0); n1 = ROT(n1); }
#ifdef K8
            ST8(((int5){0, k_slot, 0, k_ch, 0}), k_cache, v_bf16_mul_b(n0, (bfloat128)16.0f))
            ST8(((int5){0, k_slot, 1, k_ch, 0}), k_cache, v_bf16_mul_b(n1, (bfloat128)16.0f))
#else
            v_bf16_st_tnsr(((int5){0, k_slot, 0, k_ch, 0}), k_cache, n0);
            v_bf16_st_tnsr(((int5){0, k_slot, 1, k_ch, 0}), k_cache, n1);
#endif
        }
        const bfloat128 v0 = v_bf16_ld_tnsr_b(((int5){256, t, 0, 0, 0}), kv), v1 = v_bf16_ld_tnsr_b(((int5){384, t, 0, 0, 0}), kv);
#ifdef V8
        bfloat256 vh;
        vh.v1 = v_bf16_mul_b(v0, vs);
        vh.v2 = v_bf16_mul_b(v1, vs);
        v_f8_st_tnsr(((int5){0, (v_slot & ~255) | ((v_slot & 127) << 1) | ((v_slot >> 7) & 1), v_page, 0, 0}), v_cache,
                     convert_bfloat256_to_minifloat256(vh, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#elif defined(VPAIR)
        v_bf16_st_tnsr(((int5){0, v_slot, v_page, 0, 0}), v_cache, v0);
        v_bf16_st_tnsr(((int5){128, v_slot, v_page, 0, 0}), v_cache, v1);
#else
        v_bf16_st_tnsr(((int5){0, vp, 0, v_ch, 0}), v_cache, v0);
        v_bf16_st_tnsr(((int5){0, vp, 1, v_ch, 0}), v_cache, v1);
#endif
    }
}
