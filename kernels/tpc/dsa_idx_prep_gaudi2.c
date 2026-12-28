// dsa_idx_prep_gaudi2.c: NemoChonk DSA Lightning Indexer pre-MME prep:
//   1. k_ln = LayerNorm(k_raw, k_norm_w, k_norm_b, eps) over 128 dims (two-pass variance, NoPE)
//   2. FP8 build (default): exact upward power-of-two UE8M0 quantization for Gaudi 2 fp8_143 (bias 7, max 240.0)
//      of k_ln -> k_cache fp8 {128, Lmax} + k_scale f32 {1, Lmax} at row slot = cursor + coff + t,
//      and of each query head q_raw[h] -> q_out fp8 {128, H_idx * T}, folding q_scale * weights_scale into
//      w_eff f32 {64, T} (lanes 0..H_idx-1 hold signed w_raw[h] * q_scale[h] * wscale, lanes H_idx..63 = 0).
//      All stores use unpartial v_*_st_tnsr with hardware dim0 culling (zero partialStore / rmwStore / scalarSt / sqz).
//   3. -DIDX_BF16 build: stores BF16 k_ln -> k_cache bf16 {128, Lmax}, q_raw -> q_out bf16 {128, H_idx * T},
//      and w_eff = w_raw[h] * wscale.
//
// Runtime H_idx <= 64 (Nano 4, Flash 8), W_STRIDE = get_dim_size(w_raw, 0) >= H_idx.
// Scalars: H_idx, coff, eps_bits, wscale_bits. Index space: {T}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))

#define REDUCE64_PAIR(a_, b_, P8, P4, P2, P1) do { \
    float64 _ra = MOVDG_ALL((a_), 1, 2, 3, 0, (a_)); \
    float64 _rb = MOVDG_ALL((b_), 1, 2, 3, 0, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
    _ra = MOVDG_ALL((a_), 2, 3, 0, 1, (a_)); \
    _rb = MOVDG_ALL((b_), 2, 3, 0, 1, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
    _ra = v_f32_shuffle_b((a_), P8, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P8, 0, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
    _ra = v_f32_shuffle_b((a_), P4, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P4, 0, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
    _ra = v_f32_shuffle_b((a_), P2, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P2, 0, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
    _ra = v_f32_shuffle_b((a_), P1, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P1, 0, (b_)); \
    (a_) = (a_) + _ra; (b_) = (b_) + _rb; \
} while (0)

#ifndef IDX_BF16
#define REDUCE_MAX64_PAIR(a_, b_, P8, P4, P2, P1) do { \
    float64 _ra = MOVDG_ALL((a_), 1, 2, 3, 0, (a_)); \
    float64 _rb = MOVDG_ALL((b_), 1, 2, 3, 0, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
    _ra = MOVDG_ALL((a_), 2, 3, 0, 1, (a_)); \
    _rb = MOVDG_ALL((b_), 2, 3, 0, 1, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
    _ra = v_f32_shuffle_b((a_), P8, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P8, 0, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
    _ra = v_f32_shuffle_b((a_), P4, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P4, 0, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
    _ra = v_f32_shuffle_b((a_), P2, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P2, 0, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
    _ra = v_f32_shuffle_b((a_), P1, 0, (a_)); \
    _rb = v_f32_shuffle_b((b_), P1, 0, (b_)); \
    (a_) = v_f32_max_b((a_), _ra); (b_) = v_f32_max_b((b_), _rb); \
} while (0)

#define REDUCE_MAX64_QUAD(a_, b_, c_, d_, P8, P4, P2, P1) do { \
    float64 _r0 = MOVDG_ALL((a_), 1, 2, 3, 0, (a_)); \
    float64 _r1 = MOVDG_ALL((b_), 1, 2, 3, 0, (b_)); \
    float64 _r2 = MOVDG_ALL((c_), 1, 2, 3, 0, (c_)); \
    float64 _r3 = MOVDG_ALL((d_), 1, 2, 3, 0, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
    _r0 = MOVDG_ALL((a_), 2, 3, 0, 1, (a_)); \
    _r1 = MOVDG_ALL((b_), 2, 3, 0, 1, (b_)); \
    _r2 = MOVDG_ALL((c_), 2, 3, 0, 1, (c_)); \
    _r3 = MOVDG_ALL((d_), 2, 3, 0, 1, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
    _r0 = v_f32_shuffle_b((a_), P8, 0, (a_)); \
    _r1 = v_f32_shuffle_b((b_), P8, 0, (b_)); \
    _r2 = v_f32_shuffle_b((c_), P8, 0, (c_)); \
    _r3 = v_f32_shuffle_b((d_), P8, 0, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
    _r0 = v_f32_shuffle_b((a_), P4, 0, (a_)); \
    _r1 = v_f32_shuffle_b((b_), P4, 0, (b_)); \
    _r2 = v_f32_shuffle_b((c_), P4, 0, (c_)); \
    _r3 = v_f32_shuffle_b((d_), P4, 0, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
    _r0 = v_f32_shuffle_b((a_), P2, 0, (a_)); \
    _r1 = v_f32_shuffle_b((b_), P2, 0, (b_)); \
    _r2 = v_f32_shuffle_b((c_), P2, 0, (c_)); \
    _r3 = v_f32_shuffle_b((d_), P2, 0, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
    _r0 = v_f32_shuffle_b((a_), P1, 0, (a_)); \
    _r1 = v_f32_shuffle_b((b_), P1, 0, (b_)); \
    _r2 = v_f32_shuffle_b((c_), P1, 0, (c_)); \
    _r3 = v_f32_shuffle_b((d_), P1, 0, (d_)); \
    (a_) = v_f32_max_b((a_), _r0); (b_) = v_f32_max_b((b_), _r1); \
    (c_) = v_f32_max_b((c_), _r2); (d_) = v_f32_max_b((d_), _r3); \
} while (0)

#define UE8M0_FROM_AMAX(a_, sc_, isc_) do { \
    const int64 _u = *(const int64*)&(a_); \
    const int64 _e = v_i32_min_b(v_i32_max_b(v_i32_shr_b(_u + 0x0FFFFF, 23) - 7, 1), 254); \
    const int64 _sb = v_i32_shl_b(_e, 23); \
    const int64 _ib = v_i32_shl_b(254 - _e, 23); \
    const float64 _sf = *(const float64*)&_sb, _if = *(const float64*)&_ib; \
    sc_ = v_f32_sel_grt_f32_b((a_), 1e-30f, _sf, 1.0f); \
    isc_ = v_f32_sel_grt_f32_b((a_), 1e-30f, _if, 0.0f); \
} while (0)

#define UE8M0_FROM_AMAX_2(a0_, a1_, sc0_, isc0_, sc1_, isc1_) do { \
    const int64 _u0 = *(const int64*)&(a0_), _u1 = *(const int64*)&(a1_); \
    const int64 _p0 = _u0 + 0x0FFFFF, _p1 = _u1 + 0x0FFFFF; \
    const int64 _s0 = v_i32_shr_b(_p0, 23) - 7, _s1 = v_i32_shr_b(_p1, 23) - 7; \
    const int64 _e0 = v_i32_min_b(v_i32_max_b(_s0, 1), 254); \
    const int64 _e1 = v_i32_min_b(v_i32_max_b(_s1, 1), 254); \
    const int64 _sb0 = v_i32_shl_b(_e0, 23), _sb1 = v_i32_shl_b(_e1, 23); \
    const int64 _ib0 = v_i32_shl_b(254 - _e0, 23), _ib1 = v_i32_shl_b(254 - _e1, 23); \
    const float64 _sf0 = *(const float64*)&_sb0, _sf1 = *(const float64*)&_sb1; \
    const float64 _if0 = *(const float64*)&_ib0, _if1 = *(const float64*)&_ib1; \
    sc0_ = v_f32_sel_grt_f32_b((a0_), 1e-30f, _sf0, 1.0f); \
    sc1_ = v_f32_sel_grt_f32_b((a1_), 1e-30f, _sf1, 1.0f); \
    isc0_ = v_f32_sel_grt_f32_b((a0_), 1e-30f, _if0, 0.0f); \
    isc1_ = v_f32_sel_grt_f32_b((a1_), 1e-30f, _if1, 0.0f); \
} while (0)

#define UE8M0_FROM_AMAX_4(a0_, a1_, a2_, a3_, sc0_, isc0_, sc1_, isc1_, sc2_, isc2_, sc3_, isc3_) do { \
    const int64 _u0 = *(const int64*)&(a0_), _u1 = *(const int64*)&(a1_); \
    const int64 _u2 = *(const int64*)&(a2_), _u3 = *(const int64*)&(a3_); \
    const int64 _p0 = _u0 + 0x0FFFFF, _p1 = _u1 + 0x0FFFFF, _p2 = _u2 + 0x0FFFFF, _p3 = _u3 + 0x0FFFFF; \
    const int64 _s0 = v_i32_shr_b(_p0, 23) - 7, _s1 = v_i32_shr_b(_p1, 23) - 7; \
    const int64 _s2 = v_i32_shr_b(_p2, 23) - 7, _s3 = v_i32_shr_b(_p3, 23) - 7; \
    const int64 _e0 = v_i32_min_b(v_i32_max_b(_s0, 1), 254); \
    const int64 _e1 = v_i32_min_b(v_i32_max_b(_s1, 1), 254); \
    const int64 _e2 = v_i32_min_b(v_i32_max_b(_s2, 1), 254); \
    const int64 _e3 = v_i32_min_b(v_i32_max_b(_s3, 1), 254); \
    const int64 _sb0 = v_i32_shl_b(_e0, 23), _sb1 = v_i32_shl_b(_e1, 23); \
    const int64 _sb2 = v_i32_shl_b(_e2, 23), _sb3 = v_i32_shl_b(_e3, 23); \
    const int64 _ib0 = v_i32_shl_b(254 - _e0, 23), _ib1 = v_i32_shl_b(254 - _e1, 23); \
    const int64 _ib2 = v_i32_shl_b(254 - _e2, 23), _ib3 = v_i32_shl_b(254 - _e3, 23); \
    sc0_ = v_f32_sel_grt_f32_b((a0_), 1e-30f, *(const float64*)&_sb0, 1.0f); \
    sc1_ = v_f32_sel_grt_f32_b((a1_), 1e-30f, *(const float64*)&_sb1, 1.0f); \
    sc2_ = v_f32_sel_grt_f32_b((a2_), 1e-30f, *(const float64*)&_sb2, 1.0f); \
    sc3_ = v_f32_sel_grt_f32_b((a3_), 1e-30f, *(const float64*)&_sb3, 1.0f); \
    isc0_ = v_f32_sel_grt_f32_b((a0_), 1e-30f, *(const float64*)&_ib0, 0.0f); \
    isc1_ = v_f32_sel_grt_f32_b((a1_), 1e-30f, *(const float64*)&_ib1, 0.0f); \
    isc2_ = v_f32_sel_grt_f32_b((a2_), 1e-30f, *(const float64*)&_ib2, 0.0f); \
    isc3_ = v_f32_sel_grt_f32_b((a3_), 1e-30f, *(const float64*)&_ib3, 0.0f); \
} while (0)

#define SHIFT_HI_F8(v_) ({ \
    const float64 _vf = *(const float64*)&(v_); \
    const float64 _vh = MOVDG_ALL(_vf, 2, 3, 0, 1, _vf); \
    *(const minifloat256*)&_vh; \
})

// Process 4 query heads [h0..h0+3] for token tok_ in 4-way VLIW lockstep (zero VLM spills):
// - Immediately collapse each float128 -> scalar-vector amax so only 4 bfloat128 + 4 float64 stay live
// - 4-way lockstep REDUCE_MAX64_QUAD + UE8M0_FROM_AMAX_4 hides all 4-cycle VPU latency
// - 2 heads packed per v_convert_bf16_to_f8_all_b + unpartial v_f8_st_tnsr (dim0=128 hardware culling)
#define Q_QUAD_FP8(tok_, h0_, w_base_, w_eff_) do { \
    const int _row_base = (tok_) * H_idx + (h0_); \
    const bfloat128 _qb0 = v_bf16_ld_tnsr_b((int5){128 * ((h0_) + 0), (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
    const bfloat128 _qb1 = v_bf16_ld_tnsr_b((int5){128 * ((h0_) + 1), (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
    const bfloat128 _qb2 = v_bf16_ld_tnsr_b((int5){128 * ((h0_) + 2), (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
    const bfloat128 _qb3 = v_bf16_ld_tnsr_b((int5){128 * ((h0_) + 3), (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
    float64 _a0, _a1, _a2, _a3; \
    { const float128 _f = v_convert_bf16_to_f32_all_b(_qb0); _a0 = v_f32_max_b(v_f32_abs_b(_f.v1), v_f32_abs_b(_f.v2)); } \
    { const float128 _f = v_convert_bf16_to_f32_all_b(_qb1); _a1 = v_f32_max_b(v_f32_abs_b(_f.v1), v_f32_abs_b(_f.v2)); } \
    { const float128 _f = v_convert_bf16_to_f32_all_b(_qb2); _a2 = v_f32_max_b(v_f32_abs_b(_f.v1), v_f32_abs_b(_f.v2)); } \
    { const float128 _f = v_convert_bf16_to_f32_all_b(_qb3); _a3 = v_f32_max_b(v_f32_abs_b(_f.v1), v_f32_abs_b(_f.v2)); } \
    REDUCE_MAX64_QUAD(_a0, _a1, _a2, _a3, P8, P4, P2, P1); \
    float64 _sc0, _isc0, _sc1, _isc1, _sc2, _isc2, _sc3, _isc3; \
    UE8M0_FROM_AMAX_4(_a0, _a1, _a2, _a3, _sc0, _isc0, _sc1, _isc1, _sc2, _isc2, _sc3, _isc3); \
    const float64 _m0 = (w_base_) * _sc0; \
    const float64 _m1 = (w_base_) * _sc1; \
    const float64 _m2 = (w_base_) * _sc2; \
    const float64 _m3 = (w_base_) * _sc3; \
    const bfloat128 _ibf0 = v_convert_f32_to_bf16_all_b((float128){_isc0, _isc0}, SW_RHNE); \
    const bfloat128 _ibf1 = v_convert_f32_to_bf16_all_b((float128){_isc1, _isc1}, SW_RHNE); \
    const bfloat128 _ibf2 = v_convert_f32_to_bf16_all_b((float128){_isc2, _isc2}, SW_RHNE); \
    const bfloat128 _ibf3 = v_convert_f32_to_bf16_all_b((float128){_isc3, _isc3}, SW_RHNE); \
    bfloat256 _bp0, _bp1, _bp2, _bp3; \
    _bp0.v1 = v_bf16_mul_b(_qb0, _ibf0); _bp0.v2 = (bfloat128)0; \
    _bp1.v1 = v_bf16_mul_b(_qb1, _ibf1); _bp1.v2 = (bfloat128)0; \
    _bp2.v1 = v_bf16_mul_b(_qb2, _ibf2); _bp2.v2 = (bfloat128)0; \
    _bp3.v1 = v_bf16_mul_b(_qb3, _ibf3); _bp3.v2 = (bfloat128)0; \
    const minifloat256 _f8_0 = v_convert_bf16_to_f8_all_b(_bp0, SW_RHNE | SW_CLIP_FP); \
    const minifloat256 _f8_1 = v_convert_bf16_to_f8_all_b(_bp1, SW_RHNE | SW_CLIP_FP); \
    const minifloat256 _f8_2 = v_convert_bf16_to_f8_all_b(_bp2, SW_RHNE | SW_CLIP_FP); \
    const minifloat256 _f8_3 = v_convert_bf16_to_f8_all_b(_bp3, SW_RHNE | SW_CLIP_FP); \
    v_f8_st_tnsr((int5){0, _row_base + 0, 0, 0, 0}, q_out, _f8_0, SW_PACK | SW_PCK_16_TO_8); \
    v_f8_st_tnsr((int5){0, _row_base + 1, 0, 0, 0}, q_out, _f8_1, SW_PACK | SW_PCK_16_TO_8); \
    v_f8_st_tnsr((int5){0, _row_base + 2, 0, 0, 0}, q_out, _f8_2, SW_PACK | SW_PCK_16_TO_8); \
    v_f8_st_tnsr((int5){0, _row_base + 3, 0, 0, 0}, q_out, _f8_3, SW_PACK | SW_PCK_16_TO_8); \
    (w_eff_) = v_f32_sel_eq_i32_b(lane, (h0_) + 0, _m0, (w_eff_)); \
    (w_eff_) = v_f32_sel_eq_i32_b(lane, (h0_) + 1, _m1, (w_eff_)); \
    (w_eff_) = v_f32_sel_eq_i32_b(lane, (h0_) + 2, _m2, (w_eff_)); \
    (w_eff_) = v_f32_sel_eq_i32_b(lane, (h0_) + 3, _m3, (w_eff_)); \
} while (0)
#endif

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

#ifdef IDX_BF16
#define Q_COPY_BF16(tok_) do { \
    const float128 _wr = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, (tok_), 0, 0, 0}, w_raw, SW_UNPACK | SW_L0CS)); \
    const float64 _we = v_f32_sel_less_i32_b(lane, H_idx, _wr.v1 * wscale, 0.0f); \
    v_f32_st_tnsr((int5){0, (tok_), 0, 0, 0}, w_eff_out, _we); \
    if (H_idx == 8) { \
        const int _rb = (tok_) * 8; \
        const bfloat128 _q0 = v_bf16_ld_tnsr_b((int5){0,   (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q1 = v_bf16_ld_tnsr_b((int5){128, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q2 = v_bf16_ld_tnsr_b((int5){256, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q3 = v_bf16_ld_tnsr_b((int5){384, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        v_bf16_st_tnsr((int5){0, _rb + 0, 0, 0, 0}, q_out, _q0); \
        v_bf16_st_tnsr((int5){0, _rb + 1, 0, 0, 0}, q_out, _q1); \
        v_bf16_st_tnsr((int5){0, _rb + 2, 0, 0, 0}, q_out, _q2); \
        v_bf16_st_tnsr((int5){0, _rb + 3, 0, 0, 0}, q_out, _q3); \
        const bfloat128 _q4 = v_bf16_ld_tnsr_b((int5){512, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q5 = v_bf16_ld_tnsr_b((int5){640, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q6 = v_bf16_ld_tnsr_b((int5){768, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q7 = v_bf16_ld_tnsr_b((int5){896, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        v_bf16_st_tnsr((int5){0, _rb + 4, 0, 0, 0}, q_out, _q4); \
        v_bf16_st_tnsr((int5){0, _rb + 5, 0, 0, 0}, q_out, _q5); \
        v_bf16_st_tnsr((int5){0, _rb + 6, 0, 0, 0}, q_out, _q6); \
        v_bf16_st_tnsr((int5){0, _rb + 7, 0, 0, 0}, q_out, _q7); \
    } else if (H_idx == 4) { \
        const int _rb = (tok_) * 4; \
        const bfloat128 _q0 = v_bf16_ld_tnsr_b((int5){0,   (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q1 = v_bf16_ld_tnsr_b((int5){128, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q2 = v_bf16_ld_tnsr_b((int5){256, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        const bfloat128 _q3 = v_bf16_ld_tnsr_b((int5){384, (tok_), 0, 0, 0}, q_raw, SW_L0CS); \
        v_bf16_st_tnsr((int5){0, _rb + 0, 0, 0, 0}, q_out, _q0); \
        v_bf16_st_tnsr((int5){0, _rb + 1, 0, 0, 0}, q_out, _q1); \
        v_bf16_st_tnsr((int5){0, _rb + 2, 0, 0, 0}, q_out, _q2); \
        v_bf16_st_tnsr((int5){0, _rb + 3, 0, 0, 0}, q_out, _q3); \
    } else { \
        for (int _h = 0; _h < H_idx; ++_h) { \
            v_bf16_st_tnsr((int5){0, (tok_) * H_idx + _h, 0, 0, 0}, q_out, \
                           v_bf16_ld_tnsr_b((int5){128 * _h, (tok_), 0, 0, 0}, q_raw, SW_L0CS)); \
        } \
    } \
} while (0)
#endif

#ifdef IDX_BF16
void main(tensor q_raw, tensor k_raw, tensor w_raw, tensor k_norm_w, tensor k_norm_b, tensor cursor,
          tensor q_out, tensor w_eff_out, tensor k_cache,
          int H_idx, int coff, int eps_bits, int wscale_bits)
#else
void main(tensor q_raw, tensor k_raw, tensor w_raw, tensor k_norm_w, tensor k_norm_b, tensor cursor,
          tensor q_out, tensor w_eff_out, tensor k_cache, tensor k_scale_cache,
          int H_idx, int coff, int eps_bits, int wscale_bits)
#endif
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const float eps = *(const float*)&eps_bits;
    const float wscale = *(const float*)&wscale_bits;
    const float inv128 = 0.0078125f;

    // SW_UNPACK + v_convert_bf16_to_f32_all_b produces exact linear float128 in 1 VPU op.
    const float128 kw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, k_norm_w, SW_UNPACK));
    const float128 kb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(zc, k_norm_b, SW_UNPACK));

    const int t_end = idx[0] + isz[0];
    for (int t = idx[0]; t < t_end; t += 2) {
        const int has2 = (t + 1 < t_end);
        const int t1 = has2 ? (t + 1) : t;
        const int slot0 = cur + t;
        const int slot1 = cur + t1;

        // 1. Indexer keys: 2-token lockstep LayerNorm(128) sharing ONE v_rsqrt_f32 (2 static lookups total).
        const float128 kf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, t,  0, 0, 0}, k_raw, SW_UNPACK | SW_L0CS));
        const float128 kf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, t1, 0, 0, 0}, k_raw, SW_UNPACK | SW_L0CS));
        float64 km0 = kf0.v1 + kf0.v2;
        float64 km1 = kf1.v1 + kf1.v2;
        REDUCE64_PAIR(km0, km1, P8, P4, P2, P1);
        km0 = km0 * inv128;
        km1 = km1 * inv128;
        const float128 kd0 = v_f32_sub_x2_b(kf0, km0, km0);
        const float128 kd1 = v_f32_sub_x2_b(kf1, km1, km1);
        float64 kv0 = kd0.v1 * kd0.v1 + kd0.v2 * kd0.v2;
        float64 kv1 = kd1.v1 * kd1.v1 + kd1.v2 * kd1.v2;
        REDUCE64_PAIR(kv0, kv1, P8, P4, P2, P1);
        const float64 kv_both = v_f32_sel_less_i32_b(lane, 32, kv0 * inv128 + eps, kv1 * inv128 + eps);
        const float64 kr_both = v_rsqrt_f32(kv_both);
        const float64 kr0 = MOVDG_ALL(kr_both, 0, 0, 0, 0, kr_both);
        const float64 kr1 = MOVDG_ALL(kr_both, 2, 2, 2, 2, kr_both);

        const float128 kd0r = v_f32_mul_x2_b(kd0, kr0, kr0);
        const float128 kd1r = v_f32_mul_x2_b(kd1, kr1, kr1);
        float128 kln0, kln1;
        kln0.v1 = v_f32_mac_b(kd0r.v1, kw.v1, kb.v1);
        kln0.v2 = v_f32_mac_b(kd0r.v2, kw.v2, kb.v2);
        kln1.v1 = v_f32_mac_b(kd1r.v1, kw.v1, kb.v1);
        kln1.v2 = v_f32_mac_b(kd1r.v2, kw.v2, kb.v2);

#ifdef IDX_BF16
        v_bf16_st_tnsr((int5){0, slot0, 0, 0, 0}, k_cache, convert_float128_to_bfloat128(kln0, SW_LINEAR | SW_RHNE));
        if (has2) {
            v_bf16_st_tnsr((int5){0, slot1, 0, 0, 0}, k_cache, convert_float128_to_bfloat128(kln1, SW_LINEAR | SW_RHNE));
        }
        Q_COPY_BF16(t);
        if (has2) {
            Q_COPY_BF16(t1);
        }
#else
        float64 ka0 = v_f32_max_b(v_f32_abs_b(kln0.v1), v_f32_abs_b(kln0.v2));
        float64 ka1 = v_f32_max_b(v_f32_abs_b(kln1.v1), v_f32_abs_b(kln1.v2));
        REDUCE_MAX64_PAIR(ka0, ka1, P8, P4, P2, P1);
        float64 ksc0, kisc0, ksc1, kisc1;
        UE8M0_FROM_AMAX_2(ka0, ka1, ksc0, kisc0, ksc1, kisc1);
        const float128 ks0 = v_f32_mul_x2_b(kln0, kisc0, kisc0);
        const float128 ks1 = v_f32_mul_x2_b(kln1, kisc1, kisc1);
        float256 kp;
        kp.v1 = ks0.v1; kp.v2 = ks0.v2; kp.v3 = ks1.v1; kp.v4 = ks1.v2;
        const minifloat256 kf8 = convert_float256_to_minifloat256(kp, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_f8_st_tnsr((int5){0, slot0, 0, 0, 0}, k_cache, kf8);
        v_f32_st_tnsr((int5){0, slot0, 0, 0, 0}, k_scale_cache, ksc0);
        if (has2) {
            v_f8_st_tnsr((int5){0, slot1, 0, 0, 0}, k_cache, SHIFT_HI_F8(kf8));
            v_f32_st_tnsr((int5){0, slot1, 0, 0, 0}, k_scale_cache, ksc1);
        }

        // 2. Indexer queries (H_idx heads of 128) + effective signed head weights w_eff[0..H_idx-1].
        const int n_toks = has2 ? 2 : 1;
        for (int ti = 0; ti < n_toks; ++ti) {
            const int tok = t + ti;
            const float128 wr = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, tok, 0, 0, 0}, w_raw, SW_UNPACK | SW_L0CS));
            const float64 w_base = wr.v1 * wscale;
            float64 w_eff = 0.f;
            if (H_idx == 8) {
                Q_QUAD_FP8(tok, 0, w_base, w_eff);
                Q_QUAD_FP8(tok, 4, w_base, w_eff);
            } else if (H_idx == 4) {
                Q_QUAD_FP8(tok, 0, w_base, w_eff);
            } else {
                int h = 0;
                for (; h + 4 <= H_idx; h += 4) {
                    Q_QUAD_FP8(tok, h, w_base, w_eff);
                }
                for (; h < H_idx; ++h) {
                    const bfloat128 qb = v_bf16_ld_tnsr_b((int5){128 * h, tok, 0, 0, 0}, q_raw, SW_L0CS);
                    const float128 qf = v_convert_bf16_to_f32_all_b(qb);
                    float64 qa = v_f32_max_b(v_f32_abs_b(qf.v1), v_f32_abs_b(qf.v2));
                    float64 qd = qa;
                    REDUCE_MAX64_PAIR(qa, qd, P8, P4, P2, P1);
                    float64 qsc, qisc;
                    UE8M0_FROM_AMAX(qa, qsc, qisc);
                    bfloat256 bp;
                    bp.v1 = v_bf16_mul_b(qb, v_convert_f32_to_bf16_all_b((float128){qisc, qisc}, SW_RHNE));
                    bp.v2 = (bfloat128)0;
                    v_f8_st_tnsr((int5){0, tok * H_idx + h, 0, 0, 0}, q_out,
                                 v_convert_bf16_to_f8_all_b(bp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                    w_eff = v_f32_sel_eq_i32_b(lane, h, w_base * qsc, w_eff);
                }
            }
            v_f32_st_tnsr((int5){0, tok, 0, 0, 0}, w_eff_out, w_eff);
        }
#endif
    }
}
