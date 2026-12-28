// dsa_kv_write_gaudi2.c: writes single-head K[256] and V[256] (NoPE) into NemoChonk Sparse MQA cache
// at row slot = cursor + coff + t.
//
// Builds:
//   default (FP8, KvCacheFormat::Fp8Group128F32Scale, 528 B/tok):
//     in0 k_in bf16 {256, T}, in1 v_in bf16 {256, T}, in2 cursor i32 {1}
//     out0 k_cache fp8 {256, Lmax}, out1 v_cache fp8 {256, Lmax}, out2 kv_scale f32 {4, Lmax}
//     Per-128 exact upward power-of-two UE8M0 scales for Gaudi 2 fp8_143 (bias 7, max 240.0):
//     kv_scale[:, slot] = [ks0, ks1, vs0, vs1].
//     Dual-group packed reduction across 4 tokens simultaneously (av0..av3) cuts reduction/UE8M0
//     VPU ops ~3x while keeping 4-way ILP to hide Gaudi 2's 4-cycle VPU latency (0 bit diffs, 0 SFU).
//   -DKV_BF16 (BF16 default, 1,024 B/tok):
//     in0 k_in bf16 {256, T}, in1 v_in bf16 {256, T}, in2 cursor i32 {1}
//     out0 k_cache bf16 {256, Lmax}, out1 v_cache bf16 {256, Lmax}
//
// Scalars: coff. Index space: {T}.

#ifndef KV_BF16
#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define WR_DG1 MkWrA(0b00, 0b11, 0b00, 0b00)
#define WR_DG2 MkWrA(0b00, 0b00, 0b11, 0b00)
#define WR_DG3 MkWrA(0b00, 0b00, 0b00, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define MUL2(a_, b1_, b2_) v_f32_mul_x2_b((a_), (b1_), (b2_))

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

// Compute cross-DG max of one token's 4 groups (ka, kb, va, vb) and pack into DGs 0..3 of `av_`.
#define LOAD_AND_PACK_TOK(t_, ka_, kb_, va_, vb_, av_) do { \
    int5 _sr = {0, (t_), 0, 0, 0}; \
    ka_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_sr, k_in)); \
    va_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_sr, v_in)); \
    _sr[0] = 128; \
    kb_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_sr, k_in)); \
    vb_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_sr, v_in)); \
    float64 _a0 = v_f32_max_b(v_f32_abs_b((ka_).v1), v_f32_abs_b((ka_).v2)); \
    float64 _a1 = v_f32_max_b(v_f32_abs_b((kb_).v1), v_f32_abs_b((kb_).v2)); \
    float64 _a2 = v_f32_max_b(v_f32_abs_b((va_).v1), v_f32_abs_b((va_).v2)); \
    float64 _a3 = v_f32_max_b(v_f32_abs_b((vb_).v1), v_f32_abs_b((vb_).v2)); \
    float64 _r0 = MOVDG_ALL(_a0, 1, 2, 3, 0, _a0); float64 _r1 = MOVDG_ALL(_a1, 1, 2, 3, 0, _a1); \
    float64 _r2 = MOVDG_ALL(_a2, 1, 2, 3, 0, _a2); float64 _r3 = MOVDG_ALL(_a3, 1, 2, 3, 0, _a3); \
    _a0 = v_f32_max_b(_a0, _r0); _a1 = v_f32_max_b(_a1, _r1); \
    _a2 = v_f32_max_b(_a2, _r2); _a3 = v_f32_max_b(_a3, _r3); \
    _r0 = MOVDG_ALL(_a0, 2, 3, 0, 1, _a0); _r1 = MOVDG_ALL(_a1, 2, 3, 0, 1, _a1); \
    _r2 = MOVDG_ALL(_a2, 2, 3, 0, 1, _a2); _r3 = MOVDG_ALL(_a3, 2, 3, 0, 1, _a3); \
    _a0 = v_f32_max_b(_a0, _r0); _a1 = v_f32_max_b(_a1, _r1); \
    _a2 = v_f32_max_b(_a2, _r2); _a3 = v_f32_max_b(_a3, _r3); \
    av_ = _a0; \
    av_ = v_f32_mov_dual_group_all_b(_a1, 0xFFFFFFFF, 0, 1, 0, 0, WR_DG1, av_); \
    av_ = v_f32_mov_dual_group_all_b(_a2, 0xFFFFFFFF, 0, 0, 2, 0, WR_DG2, av_); \
    av_ = v_f32_mov_dual_group_all_b(_a3, 0xFFFFFFFF, 0, 0, 0, 3, WR_DG3, av_); \
} while (0)

#define STORE_TOK(slot_, ka_, kb_, va_, vb_, sc_all_, isc_all_) do { \
    const float64 _kis0 = MOVDG_ALL(isc_all_, 0, 0, 0, 0, isc_all_); \
    const float64 _kis1 = MOVDG_ALL(isc_all_, 1, 1, 1, 1, isc_all_); \
    const float64 _vis0 = MOVDG_ALL(isc_all_, 2, 2, 2, 2, isc_all_); \
    const float64 _vis1 = MOVDG_ALL(isc_all_, 3, 3, 3, 3, isc_all_); \
    bfloat256 _kbf, _vbf; \
    _kbf.v1 = v_convert_f32_to_bf16_all_b(MUL2(ka_, _kis0, _kis0)); \
    _kbf.v2 = v_convert_f32_to_bf16_all_b(MUL2(kb_, _kis1, _kis1)); \
    _vbf.v1 = v_convert_f32_to_bf16_all_b(MUL2(va_, _vis0, _vis0)); \
    _vbf.v2 = v_convert_f32_to_bf16_all_b(MUL2(vb_, _vis1, _vis1)); \
    const int5 _dst = {0, (slot_), 0, 0, 0}; \
    v_f8_st_tnsr(_dst, k_cache, v_convert_bf16_to_f8_all_b(_kbf, SW_RHNE | SW_CLIP_FP)); \
    v_f8_st_tnsr(_dst, v_cache, v_convert_bf16_to_f8_all_b(_vbf, SW_RHNE | SW_CLIP_FP)); \
    const float64 _ks0 = MOVDG_ALL(sc_all_, 0, 0, 0, 0, sc_all_); \
    const float64 _ks1 = MOVDG_ALL(sc_all_, 1, 1, 1, 1, sc_all_); \
    const float64 _vs0 = MOVDG_ALL(sc_all_, 2, 2, 2, 2, sc_all_); \
    const float64 _vs1 = MOVDG_ALL(sc_all_, 3, 3, 3, 3, sc_all_); \
    float64 _sv = _ks0; \
    _sv = v_f32_sel_eq_i32_b(lane, 1, _ks1, _sv); \
    _sv = v_f32_sel_eq_i32_b(lane, 2, _vs0, _sv); \
    _sv = v_f32_sel_eq_i32_b(lane, 3, _vs1, _sv); \
    /* kv_scale is four lanes wide: the tensor bound keeps the store to those four. */ \
    v_f32_st_tnsr(_dst, kv_scale, _sv); \
} while (0)

__local__ float64 KV_TMP[32]; // 8 KiB VLM to hold 4 tokens' (ka, kb, va, vb) cleanly with 0 VRF spills
#endif

#ifdef KV_BF16
void main(tensor k_in, tensor v_in, tensor cursor, tensor k_cache, tensor v_cache, int coff)
#else
void main(tensor k_in, tensor v_in, tensor cursor, tensor k_cache, tensor v_cache, tensor kv_scale, int coff)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int t_end = idx[0] + isz[0];
#ifndef KV_BF16
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
#endif

#ifdef KV_BF16
    for (int t = idx[0]; t < t_end; ++t) {
        const int slot = cur + t;
        int5 src = {0, t, 0, 0, 0}, dst = {0, slot, 0, 0, 0};
        const bfloat128 k0 = v_bf16_ld_tnsr_b(src, k_in);
        const bfloat128 v0 = v_bf16_ld_tnsr_b(src, v_in);
        src[0] = 128;
        const bfloat128 k1 = v_bf16_ld_tnsr_b(src, k_in);
        const bfloat128 v1 = v_bf16_ld_tnsr_b(src, v_in);
        v_bf16_st_tnsr(dst, k_cache, k0);
        v_bf16_st_tnsr(dst, v_cache, v0);
        dst[0] = 128;
        v_bf16_st_tnsr(dst, k_cache, k1);
        v_bf16_st_tnsr(dst, v_cache, v1);
    }
#else
    int t = idx[0];
    for (; t + 4 <= t_end; t += 4) {
        float64 av0, av1, av2, av3;
        {
            float128 ka, kb, va, vb;
            LOAD_AND_PACK_TOK(t, ka, kb, va, vb, av0);
            KV_TMP[0] = ka.v1; KV_TMP[1] = ka.v2; KV_TMP[2] = kb.v1; KV_TMP[3] = kb.v2;
            KV_TMP[4] = va.v1; KV_TMP[5] = va.v2; KV_TMP[6] = vb.v1; KV_TMP[7] = vb.v2;
            LOAD_AND_PACK_TOK(t + 1, ka, kb, va, vb, av1);
            KV_TMP[8]  = ka.v1; KV_TMP[9]  = ka.v2; KV_TMP[10] = kb.v1; KV_TMP[11] = kb.v2;
            KV_TMP[12] = va.v1; KV_TMP[13] = va.v2; KV_TMP[14] = vb.v1; KV_TMP[15] = vb.v2;
            LOAD_AND_PACK_TOK(t + 2, ka, kb, va, vb, av2);
            KV_TMP[16] = ka.v1; KV_TMP[17] = ka.v2; KV_TMP[18] = kb.v1; KV_TMP[19] = kb.v2;
            KV_TMP[20] = va.v1; KV_TMP[21] = va.v2; KV_TMP[22] = vb.v1; KV_TMP[23] = vb.v2;
            LOAD_AND_PACK_TOK(t + 3, ka, kb, va, vb, av3);
            KV_TMP[24] = ka.v1; KV_TMP[25] = ka.v2; KV_TMP[26] = kb.v1; KV_TMP[27] = kb.v2;
            KV_TMP[28] = va.v1; KV_TMP[29] = va.v2; KV_TMP[30] = vb.v1; KV_TMP[31] = vb.v2;
        }
        // 4-way interleaved intra-DG reduction across 4 tokens (16 groups in 4 vectors, 0 stalls!)
        {
            float64 r0 = v_f32_shuffle_b(av0, P8, 0, av0), r1 = v_f32_shuffle_b(av1, P8, 0, av1);
            float64 r2 = v_f32_shuffle_b(av2, P8, 0, av2), r3 = v_f32_shuffle_b(av3, P8, 0, av3);
            av0 = v_f32_max_b(av0, r0); av1 = v_f32_max_b(av1, r1);
            av2 = v_f32_max_b(av2, r2); av3 = v_f32_max_b(av3, r3);
            r0 = v_f32_shuffle_b(av0, P4, 0, av0); r1 = v_f32_shuffle_b(av1, P4, 0, av1);
            r2 = v_f32_shuffle_b(av2, P4, 0, av2); r3 = v_f32_shuffle_b(av3, P4, 0, av3);
            av0 = v_f32_max_b(av0, r0); av1 = v_f32_max_b(av1, r1);
            av2 = v_f32_max_b(av2, r2); av3 = v_f32_max_b(av3, r3);
            r0 = v_f32_shuffle_b(av0, P2, 0, av0); r1 = v_f32_shuffle_b(av1, P2, 0, av1);
            r2 = v_f32_shuffle_b(av2, P2, 0, av2); r3 = v_f32_shuffle_b(av3, P2, 0, av3);
            av0 = v_f32_max_b(av0, r0); av1 = v_f32_max_b(av1, r1);
            av2 = v_f32_max_b(av2, r2); av3 = v_f32_max_b(av3, r3);
            r0 = v_f32_shuffle_b(av0, P1, 0, av0); r1 = v_f32_shuffle_b(av1, P1, 0, av1);
            r2 = v_f32_shuffle_b(av2, P1, 0, av2); r3 = v_f32_shuffle_b(av3, P1, 0, av3);
            av0 = v_f32_max_b(av0, r0); av1 = v_f32_max_b(av1, r1);
            av2 = v_f32_max_b(av2, r2); av3 = v_f32_max_b(av3, r3);
        }
        // 4-way interleaved UE8M0_240 for all 16 groups simultaneously!
        const int64 u0 = *(const int64*)&av0, u1 = *(const int64*)&av1;
        const int64 u2 = *(const int64*)&av2, u3 = *(const int64*)&av3;
        const int64 p0 = u0 + 0x0FFFFF, p1 = u1 + 0x0FFFFF, p2 = u2 + 0x0FFFFF, p3 = u3 + 0x0FFFFF;
        const int64 q0 = v_i32_shr_b(p0, 23) - 7, q1 = v_i32_shr_b(p1, 23) - 7;
        const int64 q2 = v_i32_shr_b(p2, 23) - 7, q3 = v_i32_shr_b(p3, 23) - 7;
        const int64 e0 = v_i32_min_b(v_i32_max_b(q0, 1), 254);
        const int64 e1 = v_i32_min_b(v_i32_max_b(q1, 1), 254);
        const int64 e2 = v_i32_min_b(v_i32_max_b(q2, 1), 254);
        const int64 e3 = v_i32_min_b(v_i32_max_b(q3, 1), 254);
        const int64 sb0 = v_i32_shl_b(e0, 23), ib0 = v_i32_shl_b(254 - e0, 23);
        const int64 sb1 = v_i32_shl_b(e1, 23), ib1 = v_i32_shl_b(254 - e1, 23);
        const int64 sb2 = v_i32_shl_b(e2, 23), ib2 = v_i32_shl_b(254 - e2, 23);
        const int64 sb3 = v_i32_shl_b(e3, 23), ib3 = v_i32_shl_b(254 - e3, 23);
        const float64 sc0  = v_f32_sel_grt_f32_b(av0, 1e-30f, *(const float64*)&sb0, 1.0f);
        const float64 sc1  = v_f32_sel_grt_f32_b(av1, 1e-30f, *(const float64*)&sb1, 1.0f);
        const float64 sc2  = v_f32_sel_grt_f32_b(av2, 1e-30f, *(const float64*)&sb2, 1.0f);
        const float64 sc3  = v_f32_sel_grt_f32_b(av3, 1e-30f, *(const float64*)&sb3, 1.0f);
        const float64 isc0 = v_f32_sel_grt_f32_b(av0, 1e-30f, *(const float64*)&ib0, 0.0f);
        const float64 isc1 = v_f32_sel_grt_f32_b(av1, 1e-30f, *(const float64*)&ib1, 0.0f);
        const float64 isc2 = v_f32_sel_grt_f32_b(av2, 1e-30f, *(const float64*)&ib2, 0.0f);
        const float64 isc3 = v_f32_sel_grt_f32_b(av3, 1e-30f, *(const float64*)&ib3, 0.0f);

        {
            float128 ka, kb, va, vb;
            ka.v1 = KV_TMP[0]; ka.v2 = KV_TMP[1]; kb.v1 = KV_TMP[2]; kb.v2 = KV_TMP[3];
            va.v1 = KV_TMP[4]; va.v2 = KV_TMP[5]; vb.v1 = KV_TMP[6]; vb.v2 = KV_TMP[7];
            STORE_TOK(cur + t, ka, kb, va, vb, sc0, isc0);
            ka.v1 = KV_TMP[8];  ka.v2 = KV_TMP[9];  kb.v1 = KV_TMP[10]; kb.v2 = KV_TMP[11];
            va.v1 = KV_TMP[12]; va.v2 = KV_TMP[13]; vb.v1 = KV_TMP[14]; vb.v2 = KV_TMP[15];
            STORE_TOK(cur + t + 1, ka, kb, va, vb, sc1, isc1);
            ka.v1 = KV_TMP[16]; ka.v2 = KV_TMP[17]; kb.v1 = KV_TMP[18]; kb.v2 = KV_TMP[19];
            va.v1 = KV_TMP[20]; va.v2 = KV_TMP[21]; vb.v1 = KV_TMP[22]; vb.v2 = KV_TMP[23];
            STORE_TOK(cur + t + 2, ka, kb, va, vb, sc2, isc2);
            ka.v1 = KV_TMP[24]; ka.v2 = KV_TMP[25]; kb.v1 = KV_TMP[26]; kb.v2 = KV_TMP[27];
            va.v1 = KV_TMP[28]; va.v2 = KV_TMP[29]; vb.v1 = KV_TMP[30]; vb.v2 = KV_TMP[31];
            STORE_TOK(cur + t + 3, ka, kb, va, vb, sc3, isc3);
        }
    }
    for (; t < t_end; ++t) {
        const int slot = cur + t;
        int5 src = {0, t, 0, 0, 0};
        const float128 ka = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(src, k_in));
        const float128 va = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(src, v_in));
        src[0] = 128;
        const float128 kb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(src, k_in));
        const float128 vb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(src, v_in));

        float64 a0 = v_f32_max_b(v_f32_abs_b(ka.v1), v_f32_abs_b(ka.v2));
        float64 a1 = v_f32_max_b(v_f32_abs_b(kb.v1), v_f32_abs_b(kb.v2));
        float64 a2 = v_f32_max_b(v_f32_abs_b(va.v1), v_f32_abs_b(va.v2));
        float64 a3 = v_f32_max_b(v_f32_abs_b(vb.v1), v_f32_abs_b(vb.v2));
        {
            float64 r0 = MOVDG_ALL(a0, 1, 2, 3, 0, a0), r1 = MOVDG_ALL(a1, 1, 2, 3, 0, a1);
            float64 r2 = MOVDG_ALL(a2, 1, 2, 3, 0, a2), r3 = MOVDG_ALL(a3, 1, 2, 3, 0, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
            r0 = MOVDG_ALL(a0, 2, 3, 0, 1, a0); r1 = MOVDG_ALL(a1, 2, 3, 0, 1, a1);
            r2 = MOVDG_ALL(a2, 2, 3, 0, 1, a2); r3 = MOVDG_ALL(a3, 2, 3, 0, 1, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
            r0 = v_f32_shuffle_b(a0, P8, 0, a0); r1 = v_f32_shuffle_b(a1, P8, 0, a1);
            r2 = v_f32_shuffle_b(a2, P8, 0, a2); r3 = v_f32_shuffle_b(a3, P8, 0, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
            r0 = v_f32_shuffle_b(a0, P4, 0, a0); r1 = v_f32_shuffle_b(a1, P4, 0, a1);
            r2 = v_f32_shuffle_b(a2, P4, 0, a2); r3 = v_f32_shuffle_b(a3, P4, 0, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
            r0 = v_f32_shuffle_b(a0, P2, 0, a0); r1 = v_f32_shuffle_b(a1, P2, 0, a1);
            r2 = v_f32_shuffle_b(a2, P2, 0, a2); r3 = v_f32_shuffle_b(a3, P2, 0, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
            r0 = v_f32_shuffle_b(a0, P1, 0, a0); r1 = v_f32_shuffle_b(a1, P1, 0, a1);
            r2 = v_f32_shuffle_b(a2, P1, 0, a2); r3 = v_f32_shuffle_b(a3, P1, 0, a3);
            a0 = v_f32_max_b(a0, r0); a1 = v_f32_max_b(a1, r1);
            a2 = v_f32_max_b(a2, r2); a3 = v_f32_max_b(a3, r3);
        }
        const int64 u0 = *(const int64*)&a0, u1 = *(const int64*)&a1;
        const int64 u2 = *(const int64*)&a2, u3 = *(const int64*)&a3;
        const int64 e0 = v_i32_min_b(v_i32_max_b(v_i32_shr_b(u0 + 0x0FFFFF, 23) - 7, 1), 254);
        const int64 e1 = v_i32_min_b(v_i32_max_b(v_i32_shr_b(u1 + 0x0FFFFF, 23) - 7, 1), 254);
        const int64 e2 = v_i32_min_b(v_i32_max_b(v_i32_shr_b(u2 + 0x0FFFFF, 23) - 7, 1), 254);
        const int64 e3 = v_i32_min_b(v_i32_max_b(v_i32_shr_b(u3 + 0x0FFFFF, 23) - 7, 1), 254);
        const int64 sb0 = v_i32_shl_b(e0, 23), ib0 = v_i32_shl_b(254 - e0, 23);
        const int64 sb1 = v_i32_shl_b(e1, 23), ib1 = v_i32_shl_b(254 - e1, 23);
        const int64 sb2 = v_i32_shl_b(e2, 23), ib2 = v_i32_shl_b(254 - e2, 23);
        const int64 sb3 = v_i32_shl_b(e3, 23), ib3 = v_i32_shl_b(254 - e3, 23);
        const float64 ks0  = v_f32_sel_grt_f32_b(a0, 1e-30f, *(const float64*)&sb0, 1.0f);
        const float64 ks1  = v_f32_sel_grt_f32_b(a1, 1e-30f, *(const float64*)&sb1, 1.0f);
        const float64 vs0  = v_f32_sel_grt_f32_b(a2, 1e-30f, *(const float64*)&sb2, 1.0f);
        const float64 vs1  = v_f32_sel_grt_f32_b(a3, 1e-30f, *(const float64*)&sb3, 1.0f);
        const float64 kis0 = v_f32_sel_grt_f32_b(a0, 1e-30f, *(const float64*)&ib0, 0.0f);
        const float64 kis1 = v_f32_sel_grt_f32_b(a1, 1e-30f, *(const float64*)&ib1, 0.0f);
        const float64 vis0 = v_f32_sel_grt_f32_b(a2, 1e-30f, *(const float64*)&ib2, 0.0f);
        const float64 vis1 = v_f32_sel_grt_f32_b(a3, 1e-30f, *(const float64*)&ib3, 0.0f);
        bfloat256 kbf, vbf;
        kbf.v1 = v_convert_f32_to_bf16_all_b(MUL2(ka, kis0, kis0));
        kbf.v2 = v_convert_f32_to_bf16_all_b(MUL2(kb, kis1, kis1));
        vbf.v1 = v_convert_f32_to_bf16_all_b(MUL2(va, vis0, vis0));
        vbf.v2 = v_convert_f32_to_bf16_all_b(MUL2(vb, vis1, vis1));
        const int5 dst = {0, slot, 0, 0, 0};
        v_f8_st_tnsr(dst, k_cache, v_convert_bf16_to_f8_all_b(kbf, SW_RHNE | SW_CLIP_FP));
        v_f8_st_tnsr(dst, v_cache, v_convert_bf16_to_f8_all_b(vbf, SW_RHNE | SW_CLIP_FP));
        float64 sv = ks0;
        sv = v_f32_sel_eq_i32_b(lane, 1, ks1, sv);
        sv = v_f32_sel_eq_i32_b(lane, 2, vs0, sv);
        sv = v_f32_sel_eq_i32_b(lane, 3, vs1, sv);
        v_f32_st_tnsr(dst, kv_scale, sv);
    }
#endif
}
