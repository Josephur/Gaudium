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
// index space {T}. scalars: T, eps_bits, qk_scale_bits, use_rope, ring (0=chunked 1M global, >0=SWA ring size).
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = _a + _r; _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = _a + _r; \
    _a = _a + v_f32_shuffle_b(_a, P8, 0, _a); _a = _a + v_f32_shuffle_b(_a, P4, 0, _a); \
    _a = _a + v_f32_shuffle_b(_a, P2, 0, _a); _a = _a + v_f32_shuffle_b(_a, P1, 0, _a); _a; })
static inline uchar256 xor_pat(uchar256 l16, int s) { uchar256 src = l16 ^ (unsigned char)s; return ((src & 7) | ((src >> 3) << 5)) | 0x80; }
#define RBF(a, b) ({ float128 _p; _p.v1 = (a); _p.v2 = (b); v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(_p)); })

void main(
    tensor q, tensor kv, tensor cursor, tensor rope_c, tensor rope_s,
#ifdef V8
    tensor sc,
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
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 rsign = v_f32_sel_less_i32_b(lane, 32, -1.0f, 1.0f);
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(((int5){0, 0, 0, 0, 0}), cursor));
    const float eps = *(float*)&eps_bits;
    const float qk_scale = *(float*)&qk_scale_bits;
    const float inv128 = 1.0f / 128.0f;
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
        float128 cf, sf;
        if (use_rope) {
            cf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_c));
            sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){0, pos, 0, 0, 0}), rope_s));
        }

        for (int h = 0; h < 32; ++h) {
            const float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){h * 128, t, 0, 0, 0}), q));
            const float64 s = v_rsqrt_f32(REDUCE64(qf.v1 * qf.v1 + qf.v2 * qf.v2, P8, P4, P2, P1) * inv128 + eps);
            const float128 qn = RBF(qf.v1 * s, qf.v2 * s);
            float128 qs = RBF(qn.v1 * qk_scale, qn.v2 * qk_scale);
            if (use_rope) {
                const float64 r1 = MOVDG_ALL(qs.v1, 2, 3, 0, 1, qs.v1) * rsign;
                const float64 r2 = MOVDG_ALL(qs.v2, 2, 3, 0, 1, qs.v2) * rsign;
                const float128 a = RBF(qs.v1 * cf.v1, qs.v2 * cf.v2);
                const float128 b = RBF(r1 * sf.v1, r2 * sf.v2);
                qs.v1 = a.v1 + b.v1;
                qs.v2 = a.v2 + b.v2;
            }
            const int g = h >> 4;
            const int hl = h & 15;
            v_bf16_st_tnsr(((int5){0, hl * subT + lt, g, sub, 0}), q_out, v_convert_f32_to_bf16_all_b(qs));
        }

        for (int g = 0; g < 2; ++g) {
            const float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){g * 128, t, 0, 0, 0}), kv));
            const float64 s = v_rsqrt_f32(REDUCE64(kf.v1 * kf.v1 + kf.v2 * kf.v2, P8, P4, P2, P1) * inv128 + eps);
            float128 kn = RBF(kf.v1 * s, kf.v2 * s);
            if (use_rope) {
                const float64 r1 = MOVDG_ALL(kn.v1, 2, 3, 0, 1, kn.v1) * rsign;
                const float64 r2 = MOVDG_ALL(kn.v2, 2, 3, 0, 1, kn.v2) * rsign;
                const float128 a = RBF(kn.v1 * cf.v1, kn.v2 * cf.v2);
                const float128 b = RBF(r1 * sf.v1, r2 * sf.v2);
                kn.v1 = a.v1 + b.v1;
                kn.v2 = a.v2 + b.v2;
            }
            v_bf16_st_tnsr(((int5){0, k_slot, g, k_ch, 0}), k_cache, v_convert_f32_to_bf16_all_b(kn));

#ifndef V8
            const bfloat128 vb = v_bf16_ld_tnsr_b(((int5){256 + g * 128, t, 0, 0, 0}), kv);
#endif
#ifdef V8
#elif defined(VPAIR)
            v_bf16_st_tnsr(((int5){g * 128, v_slot, v_page, 0, 0}), v_cache, vb);
#else
            v_bf16_st_tnsr(((int5){0, vp, g, v_ch, 0}), v_cache, vb);
#endif
        }
#ifdef V8
        bfloat256 vh;
        vh.v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){256, t, 0, 0, 0}), kv), vs);
        vh.v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b(((int5){384, t, 0, 0, 0}), kv), vs);
        v_f8_st_tnsr(((int5){0, (v_slot & ~255) | ((v_slot & 127) << 1) | ((v_slot >> 7) & 1), v_page, 0, 0}), v_cache,
                     convert_bfloat256_to_minifloat256(vh, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#endif
    }
}
