// dsa_attn_fp8_gaudi2.c: clean-room Gaudi 2 TPC kernels for opt-in NemoChonk DSA FP8 MME
// attention (GAUDIUM_NEMO_DSA_FP8_MME=1, KV = FP8, T >= 16), plus combined dense short FP8 MME:
//
// All builds use 0 SFU lookups (full 80 KiB Large VLM), 0 partialStore/rmwStore/scalarSt/sqz,
// and exact Gaudi 2 fp8_143 (bias 7, max finite 240.0) power-of-two UE8M0 scaling so untouched
// dsa_out_gaudi2.o restores final BF16.
//
// Builds:
//   -DMODE_Q_QUANT (dsa_q_quant_fp8_gaudi2.o):
//     in0 q_bf16 bf16 {256, M} -> out0 q_fp8 fp8 {256, M}, out1 q_scale f32 {64, M}
//     4-row lockstep UE8M0 quantization + 128-wide x2 scaling. Scalars: 0. Index space: {M}.
//
//   -DMODE_GATHER_FP8_MME (dsa_gather_fp8_mme_gaudi2.o):
//     in0 k_cache fp8 {256, Lmax}, in1 v_cache fp8 {256, Lmax}, in2 kv_scale f32 {4, Lmax},
//     in3 out_pos i32 {K_top, T}
//     out0 kg_fp8 fp8 {256, K_top, T}, out1 vg_fp8 fp8 {256, K_top, T},
//     out2 ks_g f32 {K_top, T}, out3 vs_g f32 {K_top, T}
//     Spill-free 4-row lockstep rescale/store + s_i32_ld_g_inc out_pos walk.
//     Scalars: NS. Index space: 2D {T, NS} (64-slot-aligned slices).
//
//   -DMODE_KV_REPACK_FP8 (dsa_kv_repack_fp8_gaudi2.o):
//     in0 k_cache fp8 {256, Lmax}, in1 v_cache fp8 {256, Lmax}, in2 kv_scale f32 {4, Lmax},
//     in3 cursor i32 {1}
//     out0 k_dense_fp8 fp8 {256, K_len}, out1 v_dense_fp8 fp8 {256, K_len},
//     out2 ks_dense f32 {K_len, 1}, out3 vs_dense f32 {K_len, 1}
//     Branch-free valid/tail split + 4-row lockstep rescale/store.
//     Scalars: coff, rows. Index space: {K_len / 64}.
//
//   -DMODE_SOFTMAX_FP8 (dsa_softmax_fp8_gaudi2.o):
//     in0 scores f32 {K_len, H_q, T}, in1 cursor i32 {1}, in2 q_scale f32 {64, H_q, T},
//     in3 ks_g f32 {K_len, KS_ROWS}, in4 vs_g f32 {K_len, KS_ROWS}
//     out0 P_fp8 fp8 {K_len, H_q, T}, out1 stats f32 {64, 2, H_q, T}
//     Uses standard v_f8_st_tnsr with dim0 == K_len hardware culling (partialStore == 0x0000!),
//     512-elem Pass 1, 4-pair EXPD_X2_512 + 256-elem EXPD_X2_256 Pass 2, x2 Pass 3.
//     Scalars: coff, attn_scale_bits. Index space: {H_q * T}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define ELEM(x_, pat_) v_f32_shuffle_b((x_), (pat_), 0, 0)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) \
    v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); \
    _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, 0)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, 0)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, 0)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, 0)); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

static inline float128 mk_f128(float64 a, float64 b) {
    float128 r; r.v1 = a; r.v2 = b; return r;
}

// Exact upward power-of-two UE8M0 scale for Gaudi 2 fp8_143 (bias 7, max finite 240.0).
// Operates on already-reduced positive/zero max `a_` (all 64 lanes identical). Zero SFU.
#define UE8M0_240_FROM_MAX(a_, sc_, isc_) do { \
    const float64 _a = (a_); \
    const int64 _u = *(const int64*)&_a; \
    const int64 _e = v_i32_min_b(v_i32_max_b(v_i32_shr_b(_u + 0x0FFFFF, 23) - 7, 1), 254); \
    const int64 _sb = v_i32_shl_b(_e, 23); \
    const int64 _ib = v_i32_shl_b(254 - _e, 23); \
    const float64 _sf = *(const float64*)&_sb, _if = *(const float64*)&_ib; \
    sc_ = v_f32_sel_grt_f32_b(_a, 1e-30f, _sf, 1.0f); \
    isc_ = v_f32_sel_grt_f32_b(_a, 1e-30f, _if, 0.0f); \
} while (0)

#if defined(MODE_Q_QUANT)

#define DG1(x_) MOVDG_ALL(x_, 1, 2, 3, 0, x_)
#define DG2(x_) MOVDG_ALL(x_, 2, 3, 0, 1, x_)
#define SHP8(x_) v_f32_shuffle_b(x_, P8, 0, 0)
#define SHP4(x_) v_f32_shuffle_b(x_, P4, 0, 0)
#define SHP2(x_) v_f32_shuffle_b(x_, P2, 0, 0)
#define SHP1(x_) v_f32_shuffle_b(x_, P1, 0, 0)
#define RED4_STEP(a0_, a1_, a2_, a3_, fn_) do { \
    a0_ = v_f32_max_b(a0_, fn_(a0_)); a1_ = v_f32_max_b(a1_, fn_(a1_)); \
    a2_ = v_f32_max_b(a2_, fn_(a2_)); a3_ = v_f32_max_b(a3_, fn_(a3_)); \
} while (0)

void main(tensor q_bf16, tensor q_fp8, tensor q_scale)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);

    const int pp_end = idx[0] + isz[0];
    const int pp_end4 = idx[0] + (isz[0] & ~3);
    int pp = idx[0];

    // 4-row lockstep quantization (fills all 4-cycle max/mov_dg/shuffle/mul_x2 slots with 0 spills!).
    for (; pp < pp_end4; pp += 4) {
        int5 c0 = {0, pp + 0, 0, 0, 0}, c1 = {0, pp + 1, 0, 0, 0};
        int5 c2 = {0, pp + 2, 0, 0, 0}, c3 = {0, pp + 3, 0, 0, 0};
        const bfloat128 b0a = v_bf16_ld_tnsr_b(c0, q_bf16, SW_L0CS); c0[0] = 128;
        const bfloat128 b0b = v_bf16_ld_tnsr_b(c0, q_bf16, SW_L0CS);
        const bfloat128 b1a = v_bf16_ld_tnsr_b(c1, q_bf16, SW_L0CS); c1[0] = 128;
        const bfloat128 b1b = v_bf16_ld_tnsr_b(c1, q_bf16, SW_L0CS);
        const bfloat128 b2a = v_bf16_ld_tnsr_b(c2, q_bf16, SW_L0CS); c2[0] = 128;
        const bfloat128 b2b = v_bf16_ld_tnsr_b(c2, q_bf16, SW_L0CS);
        const bfloat128 b3a = v_bf16_ld_tnsr_b(c3, q_bf16, SW_L0CS); c3[0] = 128;
        const bfloat128 b3b = v_bf16_ld_tnsr_b(c3, q_bf16, SW_L0CS);

        const float128 q0a = v_convert_bf16_to_f32_all_b(b0a), q0b = v_convert_bf16_to_f32_all_b(b0b);
        const float128 q1a = v_convert_bf16_to_f32_all_b(b1a), q1b = v_convert_bf16_to_f32_all_b(b1b);
        const float128 q2a = v_convert_bf16_to_f32_all_b(b2a), q2b = v_convert_bf16_to_f32_all_b(b2b);
        const float128 q3a = v_convert_bf16_to_f32_all_b(b3a), q3b = v_convert_bf16_to_f32_all_b(b3b);

        float64 m0 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(q0a.v1), v_f32_abs_b(q0a.v2)),
                                 v_f32_max_b(v_f32_abs_b(q0b.v1), v_f32_abs_b(q0b.v2)));
        float64 m1 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(q1a.v1), v_f32_abs_b(q1a.v2)),
                                 v_f32_max_b(v_f32_abs_b(q1b.v1), v_f32_abs_b(q1b.v2)));
        float64 m2 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(q2a.v1), v_f32_abs_b(q2a.v2)),
                                 v_f32_max_b(v_f32_abs_b(q2b.v1), v_f32_abs_b(q2b.v2)));
        float64 m3 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(q3a.v1), v_f32_abs_b(q3a.v2)),
                                 v_f32_max_b(v_f32_abs_b(q3b.v1), v_f32_abs_b(q3b.v2)));
        RED4_STEP(m0, m1, m2, m3, DG1);
        RED4_STEP(m0, m1, m2, m3, DG2);
        RED4_STEP(m0, m1, m2, m3, SHP8);
        RED4_STEP(m0, m1, m2, m3, SHP4);
        RED4_STEP(m0, m1, m2, m3, SHP2);
        RED4_STEP(m0, m1, m2, m3, SHP1);

        float64 s0, is0, s1, is1, s2, is2, s3, is3;
        UE8M0_240_FROM_MAX(m0, s0, is0);
        UE8M0_240_FROM_MAX(m1, s1, is1);
        UE8M0_240_FROM_MAX(m2, s2, is2);
        UE8M0_240_FROM_MAX(m3, s3, is3);

        bfloat256 qbf0, qbf1, qbf2, qbf3;
        qbf0.v1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q0a, is0, is0));
        qbf0.v2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q0b, is0, is0));
        qbf1.v1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q1a, is1, is1));
        qbf1.v2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q1b, is1, is1));
        qbf2.v1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q2a, is2, is2));
        qbf2.v2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q2b, is2, is2));
        qbf3.v1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q3a, is3, is3));
        qbf3.v2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(q3b, is3, is3));

        const int5 d0 = {0, pp + 0, 0, 0, 0}, d1 = {0, pp + 1, 0, 0, 0};
        const int5 d2 = {0, pp + 2, 0, 0, 0}, d3 = {0, pp + 3, 0, 0, 0};
        v_f8_st_tnsr(d0, q_fp8, v_convert_bf16_to_f8_all_b(qbf0, SW_RHNE | SW_CLIP_FP));
        v_f32_st_tnsr(d0, q_scale, s0);
        v_f8_st_tnsr(d1, q_fp8, v_convert_bf16_to_f8_all_b(qbf1, SW_RHNE | SW_CLIP_FP));
        v_f32_st_tnsr(d1, q_scale, s1);
        v_f8_st_tnsr(d2, q_fp8, v_convert_bf16_to_f8_all_b(qbf2, SW_RHNE | SW_CLIP_FP));
        v_f32_st_tnsr(d2, q_scale, s2);
        v_f8_st_tnsr(d3, q_fp8, v_convert_bf16_to_f8_all_b(qbf3, SW_RHNE | SW_CLIP_FP));
        v_f32_st_tnsr(d3, q_scale, s3);
    }
    for (; pp < pp_end; ++pp) {
        int5 c = {0, pp, 0, 0, 0};
        const float128 qa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, q_bf16, SW_L0CS));
        c[0] = 128;
        const float128 qb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, q_bf16, SW_L0CS));

        const float64 m0 = v_f32_max_b(v_f32_abs_b(qa.v1), v_f32_abs_b(qa.v2));
        const float64 m1 = v_f32_max_b(v_f32_abs_b(qb.v1), v_f32_abs_b(qb.v2));
        const float64 amax = REDUCE_MAX64(v_f32_max_b(m0, m1), P8, P4, P2, P1);

        float64 qsc, qisc;
        UE8M0_240_FROM_MAX(amax, qsc, qisc);

        bfloat256 qbf;
        qbf.v1 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(qa, qisc, qisc));
        qbf.v2 = v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(qb, qisc, qisc));

        const int5 dst = {0, pp, 0, 0, 0};
        v_f8_st_tnsr(dst, q_fp8, v_convert_bf16_to_f8_all_b(qbf, SW_RHNE | SW_CLIP_FP));
        v_f32_st_tnsr(dst, q_scale, qsc);
    }
}

#elif defined(MODE_GATHER_FP8_MME) || defined(MODE_KV_REPACK_FP8)

// Single-row fallback rescale/store (0 SFU divisions).
#define RESCALE_AND_STORE_KV_FP8(rk_, rv_, rs_, coord_, k_dst_, v_dst_, ksm_all_, vsm_all_) do { \
    const float64 _rsc_rs = (rs_); \
    const float64 _rsc_sw = v_f32_shuffle_b(_rsc_rs, P_SWAP1, 0, 0); \
    const float64 _rsc_max = v_f32_max_b(_rsc_rs, _rsc_sw); \
    const uint64 _rsc_udiff = v_u32_sub_b(*(const uint64*)&_rsc_max, *(const uint64*)&_rsc_rs); \
    const uint64 _rsc_urat = v_u32_sub_b((uint64)0x3F800000u, _rsc_udiff); \
    const float64 _rsc_rat_f = v_f32_sel_less_u32_b(_rsc_udiff, (uint64)(127u << 23), *(const float64*)&_rsc_urat, 0.0f); \
    float128 _rsc_sf; _rsc_sf.v1 = _rsc_rat_f; _rsc_sf.v2 = _rsc_rat_f; \
    const float64 _rsc_sp = (float64)v_convert_f32_to_bf16_all_b(_rsc_sf, SW_RHNE); \
    const float64 _rsc_sd = v_f32_mov_dual_group_all_b(_rsc_sp, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _rsc_sp); \
    { \
        bfloat256 _rsc_kb = v_convert_f8_to_bf16_all_b((rk_)); \
        _rsc_kb.v1 = v_bf16_mul_b(_rsc_kb.v1, (bfloat128)ELEM(_rsc_sd, (uchar256)0x80)); \
        _rsc_kb.v2 = v_bf16_mul_b(_rsc_kb.v2, (bfloat128)ELEM(_rsc_sd, (uchar256)0x81)); \
        v_f8_st_tnsr((coord_), (k_dst_), v_convert_bf16_to_f8_all_b(_rsc_kb, SW_RHNE | SW_CLIP_FP)); \
    } \
    { \
        bfloat256 _rsc_vb = v_convert_f8_to_bf16_all_b((rv_)); \
        _rsc_vb.v1 = v_bf16_mul_b(_rsc_vb.v1, (bfloat128)ELEM(_rsc_sd, (uchar256)0x82)); \
        _rsc_vb.v2 = v_bf16_mul_b(_rsc_vb.v2, (bfloat128)ELEM(_rsc_sd, (uchar256)0x83)); \
        v_f8_st_tnsr((coord_), (v_dst_), v_convert_bf16_to_f8_all_b(_rsc_vb, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
    } \
    const float64 _rsc_rm_dg = v_f32_mov_dual_group_all_b(_rsc_max, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _rsc_max); \
    ksm_all_ = ELEM(_rsc_rm_dg, (uchar256)0x80); \
    vsm_all_ = ELEM(_rsc_rm_dg, (uchar256)0x82); \
} while (0)

// Spill-free 4-row lockstep rescale/store: computes scales + K stores BEFORE loading V to cap
// peak VRF usage at ~20 vector registers (0 VRF spills!).
#define RESCALE_4WAY_LOAD(a0_, a1_, a2_, a3_, o0_, o1_, o2_, o3_, ld_sw_, \
                          k_dst_, v_dst_, lbase_, ks_vec_, vs_vec_) do { \
    const float64 _rs0 = v_f32_ld_tnsr_b((a0_), kv_scale, ld_sw_); \
    const float64 _rs1 = v_f32_ld_tnsr_b((a1_), kv_scale, ld_sw_); \
    const float64 _rs2 = v_f32_ld_tnsr_b((a2_), kv_scale, ld_sw_); \
    const float64 _rs3 = v_f32_ld_tnsr_b((a3_), kv_scale, ld_sw_); \
    const minifloat256 _rk0 = v_f8_ld_tnsr_b((a0_), k_cache, ld_sw_); \
    const minifloat256 _rk1 = v_f8_ld_tnsr_b((a1_), k_cache, ld_sw_); \
    const minifloat256 _rk2 = v_f8_ld_tnsr_b((a2_), k_cache, ld_sw_); \
    const minifloat256 _rk3 = v_f8_ld_tnsr_b((a3_), k_cache, ld_sw_); \
    const float64 _sw0 = v_f32_shuffle_b(_rs0, P_SWAP1, 0, 0); \
    const float64 _sw1 = v_f32_shuffle_b(_rs1, P_SWAP1, 0, 0); \
    const float64 _sw2 = v_f32_shuffle_b(_rs2, P_SWAP1, 0, 0); \
    const float64 _sw3 = v_f32_shuffle_b(_rs3, P_SWAP1, 0, 0); \
    const float64 _mx0 = v_f32_max_b(_rs0, _sw0), _mx1 = v_f32_max_b(_rs1, _sw1); \
    const float64 _mx2 = v_f32_max_b(_rs2, _sw2), _mx3 = v_f32_max_b(_rs3, _sw3); \
    const uint64 _ud0 = v_u32_sub_b(*(const uint64*)&_mx0, *(const uint64*)&_rs0); \
    const uint64 _ud1 = v_u32_sub_b(*(const uint64*)&_mx1, *(const uint64*)&_rs1); \
    const uint64 _ud2 = v_u32_sub_b(*(const uint64*)&_mx2, *(const uint64*)&_rs2); \
    const uint64 _ud3 = v_u32_sub_b(*(const uint64*)&_mx3, *(const uint64*)&_rs3); \
    const uint64 _ur0 = v_u32_sub_b((uint64)0x3F800000u, _ud0); \
    const uint64 _ur1 = v_u32_sub_b((uint64)0x3F800000u, _ud1); \
    const uint64 _ur2 = v_u32_sub_b((uint64)0x3F800000u, _ud2); \
    const uint64 _ur3 = v_u32_sub_b((uint64)0x3F800000u, _ud3); \
    const float64 _rf0 = v_f32_sel_less_u32_b(_ud0, (uint64)(127u << 23), *(const float64*)&_ur0, 0.0f); \
    const float64 _rf1 = v_f32_sel_less_u32_b(_ud1, (uint64)(127u << 23), *(const float64*)&_ur1, 0.0f); \
    const float64 _rf2 = v_f32_sel_less_u32_b(_ud2, (uint64)(127u << 23), *(const float64*)&_ur2, 0.0f); \
    const float64 _rf3 = v_f32_sel_less_u32_b(_ud3, (uint64)(127u << 23), *(const float64*)&_ur3, 0.0f); \
    float128 _sf0; _sf0.v1 = _rf0; _sf0.v2 = _rf0; \
    float128 _sf1; _sf1.v1 = _rf1; _sf1.v2 = _rf1; \
    float128 _sf2; _sf2.v1 = _rf2; _sf2.v2 = _rf2; \
    float128 _sf3; _sf3.v1 = _rf3; _sf3.v2 = _rf3; \
    const float64 _sp0 = (float64)v_convert_f32_to_bf16_all_b(_sf0, SW_RHNE); \
    const float64 _sp1 = (float64)v_convert_f32_to_bf16_all_b(_sf1, SW_RHNE); \
    const float64 _sp2 = (float64)v_convert_f32_to_bf16_all_b(_sf2, SW_RHNE); \
    const float64 _sp3 = (float64)v_convert_f32_to_bf16_all_b(_sf3, SW_RHNE); \
    const float64 _sd0 = v_f32_mov_dual_group_all_b(_sp0, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _sp0); \
    const float64 _sd1 = v_f32_mov_dual_group_all_b(_sp1, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _sp1); \
    const float64 _sd2 = v_f32_mov_dual_group_all_b(_sp2, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _sp2); \
    const float64 _sd3 = v_f32_mov_dual_group_all_b(_sp3, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _sp3); \
    const float64 _rm0 = v_f32_mov_dual_group_all_b(_mx0, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _mx0); \
    const float64 _rm1 = v_f32_mov_dual_group_all_b(_mx1, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _mx1); \
    const float64 _rm2 = v_f32_mov_dual_group_all_b(_mx2, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _mx2); \
    const float64 _rm3 = v_f32_mov_dual_group_all_b(_mx3, 0xFFFFFFFF, 0, 0, 0, 0, WRA, _mx3); \
    ks_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 0, ELEM(_rm0, (uchar256)0x80), ks_vec_); \
    vs_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 0, ELEM(_rm0, (uchar256)0x82), vs_vec_); \
    ks_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 1, ELEM(_rm1, (uchar256)0x80), ks_vec_); \
    vs_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 1, ELEM(_rm1, (uchar256)0x82), vs_vec_); \
    ks_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 2, ELEM(_rm2, (uchar256)0x80), ks_vec_); \
    vs_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 2, ELEM(_rm2, (uchar256)0x82), vs_vec_); \
    ks_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 3, ELEM(_rm3, (uchar256)0x80), ks_vec_); \
    vs_vec_ = v_f32_sel_eq_i32_b(lane, (lbase_) + 3, ELEM(_rm3, (uchar256)0x82), vs_vec_); \
    const minifloat256 _rv0 = v_f8_ld_tnsr_b((a0_), v_cache, ld_sw_); \
    const minifloat256 _rv1 = v_f8_ld_tnsr_b((a1_), v_cache, ld_sw_); \
    const minifloat256 _rv2 = v_f8_ld_tnsr_b((a2_), v_cache, ld_sw_); \
    const minifloat256 _rv3 = v_f8_ld_tnsr_b((a3_), v_cache, ld_sw_); \
    { \
        bfloat256 _k0 = v_convert_f8_to_bf16_all_b(_rk0), _k1 = v_convert_f8_to_bf16_all_b(_rk1); \
        _k0.v1 = v_bf16_mul_b(_k0.v1, (bfloat128)ELEM(_sd0, (uchar256)0x80)); \
        _k0.v2 = v_bf16_mul_b(_k0.v2, (bfloat128)ELEM(_sd0, (uchar256)0x81)); \
        _k1.v1 = v_bf16_mul_b(_k1.v1, (bfloat128)ELEM(_sd1, (uchar256)0x80)); \
        _k1.v2 = v_bf16_mul_b(_k1.v2, (bfloat128)ELEM(_sd1, (uchar256)0x81)); \
        v_f8_st_tnsr((o0_), (k_dst_), v_convert_bf16_to_f8_all_b(_k0, SW_RHNE | SW_CLIP_FP)); \
        v_f8_st_tnsr((o1_), (k_dst_), v_convert_bf16_to_f8_all_b(_k1, SW_RHNE | SW_CLIP_FP)); \
    } \
    { \
        bfloat256 _k2 = v_convert_f8_to_bf16_all_b(_rk2), _k3 = v_convert_f8_to_bf16_all_b(_rk3); \
        _k2.v1 = v_bf16_mul_b(_k2.v1, (bfloat128)ELEM(_sd2, (uchar256)0x80)); \
        _k2.v2 = v_bf16_mul_b(_k2.v2, (bfloat128)ELEM(_sd2, (uchar256)0x81)); \
        _k3.v1 = v_bf16_mul_b(_k3.v1, (bfloat128)ELEM(_sd3, (uchar256)0x80)); \
        _k3.v2 = v_bf16_mul_b(_k3.v2, (bfloat128)ELEM(_sd3, (uchar256)0x81)); \
        v_f8_st_tnsr((o2_), (k_dst_), v_convert_bf16_to_f8_all_b(_k2, SW_RHNE | SW_CLIP_FP)); \
        v_f8_st_tnsr((o3_), (k_dst_), v_convert_bf16_to_f8_all_b(_k3, SW_RHNE | SW_CLIP_FP)); \
    } \
    { \
        bfloat256 _v0 = v_convert_f8_to_bf16_all_b(_rv0), _v1 = v_convert_f8_to_bf16_all_b(_rv1); \
        _v0.v1 = v_bf16_mul_b(_v0.v1, (bfloat128)ELEM(_sd0, (uchar256)0x82)); \
        _v0.v2 = v_bf16_mul_b(_v0.v2, (bfloat128)ELEM(_sd0, (uchar256)0x83)); \
        _v1.v1 = v_bf16_mul_b(_v1.v1, (bfloat128)ELEM(_sd1, (uchar256)0x82)); \
        _v1.v2 = v_bf16_mul_b(_v1.v2, (bfloat128)ELEM(_sd1, (uchar256)0x83)); \
        v_f8_st_tnsr((o0_), (v_dst_), v_convert_bf16_to_f8_all_b(_v0, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
        v_f8_st_tnsr((o1_), (v_dst_), v_convert_bf16_to_f8_all_b(_v1, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
    } \
    { \
        bfloat256 _v2 = v_convert_f8_to_bf16_all_b(_rv2), _v3 = v_convert_f8_to_bf16_all_b(_rv3); \
        _v2.v1 = v_bf16_mul_b(_v2.v1, (bfloat128)ELEM(_sd2, (uchar256)0x82)); \
        _v2.v2 = v_bf16_mul_b(_v2.v2, (bfloat128)ELEM(_sd2, (uchar256)0x83)); \
        _v3.v1 = v_bf16_mul_b(_v3.v1, (bfloat128)ELEM(_sd3, (uchar256)0x82)); \
        _v3.v2 = v_bf16_mul_b(_v3.v2, (bfloat128)ELEM(_sd3, (uchar256)0x83)); \
        v_f8_st_tnsr((o2_), (v_dst_), v_convert_bf16_to_f8_all_b(_v2, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
        v_f8_st_tnsr((o3_), (v_dst_), v_convert_bf16_to_f8_all_b(_v3, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
    } \
} while (0)

#if defined(MODE_GATHER_FP8_MME)

#define ONE_ROW(r_, l_, p_) do { \
    const int _r = (r_), _p = (p_); \
    const int5 _o = {0, _r, t, 0, 0}; \
    if (_p < 0) { \
        v_f8_st_tnsr(_o, kg_fp8, zf8); \
        v_f8_st_tnsr(_o, vg_fp8, zf8); \
    } else { \
        const int5 _ak = {0, _p, 0, 0, 0}; \
        const minifloat256 _rk = v_f8_ld_tnsr_b(_ak, k_cache); \
        const minifloat256 _rv = v_f8_ld_tnsr_b(_ak, v_cache); \
        const float64 _rs = v_f32_ld_tnsr_b(_ak, kv_scale); \
        float64 _ksm, _vsm; \
        RESCALE_AND_STORE_KV_FP8(_rk, _rv, _rs, _o, kg_fp8, vg_fp8, _ksm, _vsm); \
        ks_vec = v_f32_sel_eq_i32_b(lane, (l_), _ksm, ks_vec); \
        vs_vec = v_f32_sel_eq_i32_b(lane, (l_), _vsm, vs_vec); \
    } \
} while (0)

void main(tensor k_cache, tensor v_cache, tensor kv_scale, tensor out_pos,
          tensor kg_fp8, tensor vg_fp8, tensor ks_g, tensor vs_g, int NS)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int K_top = get_dim_size(out_pos, 0);
    // 64-slot-aligned slices so every 64-element ks_g/vs_g vector store is disjoint and aligned.
    const int n_blks64 = K_top >> 6;
    const int blks_per_s = (n_blks64 + NS - 1) / NS;
    const int RS = blks_per_s << 6;
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P_SWAP1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int r0 = s * RS;
            const int r1 = (r0 + RS < K_top) ? (r0 + RS) : K_top;
            if (r0 >= r1) continue;

            __global__ int* pos_ptr = (__global__ int*)gen_addr((int5){r0, t, 0, 0, 0}, out_pos);
            prefetch((__global__ void*)pos_ptr);

            for (int rb64 = r0; rb64 < r1; rb64 += 64) {
                if (rb64 + 64 < r1) {
                    prefetch((__global__ void*)gen_addr((int5){rb64 + 64, t, 0, 0, 0}, out_pos));
                }
                float64 ks_vec = 0.0f;
                float64 vs_vec = 0.0f;

#pragma nounroll
                for (int l = 0; l < 64; l += 4) {
                    const int rb = rb64 + l;
                    const int p0 = s_i32_ld_g_inc(&pos_ptr);
                    const int p1 = s_i32_ld_g_inc(&pos_ptr);
                    const int p2 = s_i32_ld_g_inc(&pos_ptr);
                    const int p3 = s_i32_ld_g_inc(&pos_ptr);

                    if (s_i32_min(s_i32_min(p0, p1), s_i32_min(p2, p3)) >= 0) {
                        const int5 a0 = {0, p0, 0, 0, 0}, a1 = {0, p1, 0, 0, 0};
                        const int5 a2 = {0, p2, 0, 0, 0}, a3 = {0, p3, 0, 0, 0};
                        const int5 o0 = {0, rb + 0, t, 0, 0}, o1 = {0, rb + 1, t, 0, 0};
                        const int5 o2 = {0, rb + 2, t, 0, 0}, o3 = {0, rb + 3, t, 0, 0};
                        RESCALE_4WAY_LOAD(a0, a1, a2, a3, o0, o1, o2, o3, 0,
                                          kg_fp8, vg_fp8, l, ks_vec, vs_vec);
                    } else {
                        const minifloat256 zf8 = 0;
                        if ((p0 & p1 & p2 & p3) < 0) {
                            const int5 o0 = {0, rb + 0, t, 0, 0}, o1 = {0, rb + 1, t, 0, 0};
                            const int5 o2 = {0, rb + 2, t, 0, 0}, o3 = {0, rb + 3, t, 0, 0};
                            v_f8_st_tnsr(o0, kg_fp8, zf8); v_f8_st_tnsr(o0, vg_fp8, zf8);
                            v_f8_st_tnsr(o1, kg_fp8, zf8); v_f8_st_tnsr(o1, vg_fp8, zf8);
                            v_f8_st_tnsr(o2, kg_fp8, zf8); v_f8_st_tnsr(o2, vg_fp8, zf8);
                            v_f8_st_tnsr(o3, kg_fp8, zf8); v_f8_st_tnsr(o3, vg_fp8, zf8);
                        } else {
                            ONE_ROW(rb + 0, l + 0, p0);
                            ONE_ROW(rb + 1, l + 1, p1);
                            ONE_ROW(rb + 2, l + 2, p2);
                            ONE_ROW(rb + 3, l + 3, p3);
                        }
                    }
                }
                const int5 so = {rb64, t, 0, 0, 0};
                v_f32_st_tnsr(so, ks_g, ks_vec);
                v_f32_st_tnsr(so, vs_g, vs_vec);
            }
        }
    }
}

#else // MODE_KV_REPACK_FP8

void main(tensor k_cache, tensor v_cache, tensor kv_scale, tensor cursor,
          tensor k_dense_fp8, tensor v_dense_fp8, tensor ks_dense, tensor vs_dense,
          int coff, int rows)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int n_written = s_i32_ld_g(gen_addr(zc, cursor)) + coff + rows;
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P_SWAP1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();

    for (int blk = idx[0]; blk < idx[0] + isz[0]; ++blk) {
        const int j0 = blk << 6;
        float64 ks_vec = 0.0f;
        float64 vs_vec = 0.0f;
        int valid_n = n_written - j0;
        if (valid_n > 64) valid_n = 64;
        if (valid_n < 0) valid_n = 0;
        const int valid_n4 = valid_n & ~3;

        int l = 0;
        for (; l < valid_n4; l += 4) {
            const int5 c0 = {0, j0 + l + 0, 0, 0, 0}, c1 = {0, j0 + l + 1, 0, 0, 0};
            const int5 c2 = {0, j0 + l + 2, 0, 0, 0}, c3 = {0, j0 + l + 3, 0, 0, 0};
            RESCALE_4WAY_LOAD(c0, c1, c2, c3, c0, c1, c2, c3, SW_L0CS,
                              k_dense_fp8, v_dense_fp8, l, ks_vec, vs_vec);
        }
        for (; l < valid_n; ++l) {
            const int5 c = {0, j0 + l, 0, 0, 0};
            const minifloat256 rk = v_f8_ld_tnsr_b(c, k_cache, SW_L0CS);
            const minifloat256 rv = v_f8_ld_tnsr_b(c, v_cache, SW_L0CS);
            const float64 rs = v_f32_ld_tnsr_b(c, kv_scale, SW_L0CS);
            float64 ksm, vsm;
            RESCALE_AND_STORE_KV_FP8(rk, rv, rs, c, k_dense_fp8, v_dense_fp8, ksm, vsm);
            ks_vec = v_f32_sel_eq_i32_b(lane, l, ksm, ks_vec);
            vs_vec = v_f32_sel_eq_i32_b(lane, l, vsm, vs_vec);
        }
        if (l < 64) {
            const minifloat256 zf8 = 0;
            for (; l < 64; ++l) {
                const int5 c = {0, j0 + l, 0, 0, 0};
                v_f8_st_tnsr(c, k_dense_fp8, zf8);
                v_f8_st_tnsr(c, v_dense_fp8, zf8);
            }
        }
        const int5 so = {j0, 0, 0, 0, 0};
        v_f32_st_tnsr(so, ks_dense, ks_vec);
        v_f32_st_tnsr(so, vs_dense, vs_vec);
    }
}

#endif

#elif defined(MODE_SOFTMAX_FP8)

#define EXP_MAGIC 12582912.0f

#define EXPD_X2_512(d01_, d23_, d45_, d67_, e01_, e23_, e45_, e67_) do { \
    float128 _d01 = (d01_), _d23 = (d23_), _d45 = (d45_), _d67 = (d67_); \
    _d01.v1 = v_f32_max_b(_d01.v1, -87.0f); _d01.v2 = v_f32_max_b(_d01.v2, -87.0f); \
    _d23.v1 = v_f32_max_b(_d23.v1, -87.0f); _d23.v2 = v_f32_max_b(_d23.v2, -87.0f); \
    _d45.v1 = v_f32_max_b(_d45.v1, -87.0f); _d45.v2 = v_f32_max_b(_d45.v2, -87.0f); \
    _d67.v1 = v_f32_max_b(_d67.v1, -87.0f); _d67.v2 = v_f32_max_b(_d67.v2, -87.0f); \
    const float128 _tm01 = v_f32_add_x2_b(v_f32_mul_x2_b(_d01, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _tm23 = v_f32_add_x2_b(v_f32_mul_x2_b(_d23, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _tm45 = v_f32_add_x2_b(v_f32_mul_x2_b(_d45, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _tm67 = v_f32_add_x2_b(v_f32_mul_x2_b(_d67, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _z01 = v_f32_add_x2_b(_tm01, -EXP_MAGIC, -EXP_MAGIC); \
    const float128 _z23 = v_f32_add_x2_b(_tm23, -EXP_MAGIC, -EXP_MAGIC); \
    const float128 _z45 = v_f32_add_x2_b(_tm45, -EXP_MAGIC, -EXP_MAGIC); \
    const float128 _z67 = v_f32_add_x2_b(_tm67, -EXP_MAGIC, -EXP_MAGIC); \
    float128 _r01 = v_f32_mac_x2_b(_z01, -0.693359375f, -0.693359375f, _d01, 0, 1, 0); \
    float128 _r23 = v_f32_mac_x2_b(_z23, -0.693359375f, -0.693359375f, _d23, 0, 1, 0); \
    float128 _r45 = v_f32_mac_x2_b(_z45, -0.693359375f, -0.693359375f, _d45, 0, 1, 0); \
    float128 _r67 = v_f32_mac_x2_b(_z67, -0.693359375f, -0.693359375f, _d67, 0, 1, 0); \
    _r01 = v_f32_mac_x2_b(_z01, 2.12194440e-4f, 2.12194440e-4f, _r01, 0, 1, 0); \
    _r23 = v_f32_mac_x2_b(_z23, 2.12194440e-4f, 2.12194440e-4f, _r23, 0, 1, 0); \
    _r45 = v_f32_mac_x2_b(_z45, 2.12194440e-4f, 2.12194440e-4f, _r45, 0, 1, 0); \
    _r67 = v_f32_mac_x2_b(_z67, 2.12194440e-4f, 2.12194440e-4f, _r67, 0, 1, 0); \
    float128 _p01 = v_f32_madd_x2_vvsv_b(_r01, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    float128 _p23 = v_f32_madd_x2_vvsv_b(_r23, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    float128 _p45 = v_f32_madd_x2_vvsv_b(_r45, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    float128 _p67 = v_f32_madd_x2_vvsv_b(_r67, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.04166822507977486f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.04166822507977486f, _r23.v2); \
    _p45 = v_f32_madd_x2_vvsv_b(_p45, _r45.v1, 0.04166822507977486f, _r45.v2); \
    _p67 = v_f32_madd_x2_vvsv_b(_p67, _r67.v1, 0.04166822507977486f, _r67.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.1666642129421234f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.1666642129421234f, _r23.v2); \
    _p45 = v_f32_madd_x2_vvsv_b(_p45, _r45.v1, 0.1666642129421234f, _r45.v2); \
    _p67 = v_f32_madd_x2_vvsv_b(_p67, _r67.v1, 0.1666642129421234f, _r67.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.49999991059303284f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.49999991059303284f, _r23.v2); \
    _p45 = v_f32_madd_x2_vvsv_b(_p45, _r45.v1, 0.49999991059303284f, _r45.v2); \
    _p67 = v_f32_madd_x2_vvsv_b(_p67, _r67.v1, 0.49999991059303284f, _r67.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 1.0f, _r23.v2); \
    _p45 = v_f32_madd_x2_vvsv_b(_p45, _r45.v1, 1.0f, _r45.v2); \
    _p67 = v_f32_madd_x2_vvsv_b(_p67, _r67.v1, 1.0f, _r67.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 1.0f, _r23.v2); \
    _p45 = v_f32_madd_x2_vvsv_b(_p45, _r45.v1, 1.0f, _r45.v2); \
    _p67 = v_f32_madd_x2_vvsv_b(_p67, _r67.v1, 1.0f, _r67.v2); \
    const int64 _b0 = v_i32_add_b(*(const int64*)&_p01.v1, v_i32_shl_b(*(const int64*)&_tm01.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b1 = v_i32_add_b(*(const int64*)&_p01.v2, v_i32_shl_b(*(const int64*)&_tm01.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b2 = v_i32_add_b(*(const int64*)&_p23.v1, v_i32_shl_b(*(const int64*)&_tm23.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b3 = v_i32_add_b(*(const int64*)&_p23.v2, v_i32_shl_b(*(const int64*)&_tm23.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b4 = v_i32_add_b(*(const int64*)&_p45.v1, v_i32_shl_b(*(const int64*)&_tm45.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b5 = v_i32_add_b(*(const int64*)&_p45.v2, v_i32_shl_b(*(const int64*)&_tm45.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b6 = v_i32_add_b(*(const int64*)&_p67.v1, v_i32_shl_b(*(const int64*)&_tm67.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b7 = v_i32_add_b(*(const int64*)&_p67.v2, v_i32_shl_b(*(const int64*)&_tm67.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    (e01_).v1 = *(const float64*)&_b0; (e01_).v2 = *(const float64*)&_b1; \
    (e23_).v1 = *(const float64*)&_b2; (e23_).v2 = *(const float64*)&_b3; \
    (e45_).v1 = *(const float64*)&_b4; (e45_).v2 = *(const float64*)&_b5; \
    (e67_).v1 = *(const float64*)&_b6; (e67_).v2 = *(const float64*)&_b7; \
} while (0)

#define EXPD_X2_256(d01_, d23_, e01_, e23_) do { \
    float128 _d01 = (d01_), _d23 = (d23_); \
    _d01.v1 = v_f32_max_b(_d01.v1, -87.0f); _d01.v2 = v_f32_max_b(_d01.v2, -87.0f); \
    _d23.v1 = v_f32_max_b(_d23.v1, -87.0f); _d23.v2 = v_f32_max_b(_d23.v2, -87.0f); \
    const float128 _tm01 = v_f32_add_x2_b(v_f32_mul_x2_b(_d01, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _tm23 = v_f32_add_x2_b(v_f32_mul_x2_b(_d23, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _z01 = v_f32_add_x2_b(_tm01, -EXP_MAGIC, -EXP_MAGIC); \
    const float128 _z23 = v_f32_add_x2_b(_tm23, -EXP_MAGIC, -EXP_MAGIC); \
    float128 _r01 = v_f32_mac_x2_b(_z01, -0.693359375f, -0.693359375f, _d01, 0, 1, 0); \
    float128 _r23 = v_f32_mac_x2_b(_z23, -0.693359375f, -0.693359375f, _d23, 0, 1, 0); \
    _r01 = v_f32_mac_x2_b(_z01, 2.12194440e-4f, 2.12194440e-4f, _r01, 0, 1, 0); \
    _r23 = v_f32_mac_x2_b(_z23, 2.12194440e-4f, 2.12194440e-4f, _r23, 0, 1, 0); \
    float128 _p01 = v_f32_madd_x2_vvsv_b(_r01, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    float128 _p23 = v_f32_madd_x2_vvsv_b(_r23, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.04166822507977486f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.04166822507977486f, _r23.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.1666642129421234f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.1666642129421234f, _r23.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.49999991059303284f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 0.49999991059303284f, _r23.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 1.0f, _r23.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    _p23 = v_f32_madd_x2_vvsv_b(_p23, _r23.v1, 1.0f, _r23.v2); \
    const int64 _b0 = v_i32_add_b(*(const int64*)&_p01.v1, v_i32_shl_b(*(const int64*)&_tm01.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b1 = v_i32_add_b(*(const int64*)&_p01.v2, v_i32_shl_b(*(const int64*)&_tm01.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b2 = v_i32_add_b(*(const int64*)&_p23.v1, v_i32_shl_b(*(const int64*)&_tm23.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b3 = v_i32_add_b(*(const int64*)&_p23.v2, v_i32_shl_b(*(const int64*)&_tm23.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    (e01_).v1 = *(const float64*)&_b0; (e01_).v2 = *(const float64*)&_b1; \
    (e23_).v1 = *(const float64*)&_b2; (e23_).v2 = *(const float64*)&_b3; \
} while (0)

#define EXPD_X2_128(d01_, e01_) do { \
    float128 _d01 = (d01_); \
    _d01.v1 = v_f32_max_b(_d01.v1, -87.0f); _d01.v2 = v_f32_max_b(_d01.v2, -87.0f); \
    const float128 _tm01 = v_f32_add_x2_b(v_f32_mul_x2_b(_d01, 1.44269504088896341f, 1.44269504088896341f), EXP_MAGIC, EXP_MAGIC); \
    const float128 _z01 = v_f32_add_x2_b(_tm01, -EXP_MAGIC, -EXP_MAGIC); \
    float128 _r01 = v_f32_mac_x2_b(_z01, -0.693359375f, -0.693359375f, _d01, 0, 1, 0); \
    _r01 = v_f32_mac_x2_b(_z01, 2.12194440e-4f, 2.12194440e-4f, _r01, 0, 1, 0); \
    float128 _p01 = v_f32_madd_x2_vvsv_b(_r01, 0.0013836704893037677f, 0.008374780416488647f, 0.0013836704893037677f); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.04166822507977486f, _r01.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.1666642129421234f, _r01.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 0.49999991059303284f, _r01.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    _p01 = v_f32_madd_x2_vvsv_b(_p01, _r01.v1, 1.0f, _r01.v2); \
    const int64 _b0 = v_i32_add_b(*(const int64*)&_p01.v1, v_i32_shl_b(*(const int64*)&_tm01.v1, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    const int64 _b1 = v_i32_add_b(*(const int64*)&_p01.v2, v_i32_shl_b(*(const int64*)&_tm01.v2, 23, 0, 0, 1, 0), 0, 0, 1, 0); \
    (e01_).v1 = *(const float64*)&_b0; (e01_).v2 = *(const float64*)&_b1; \
} while (0)

#define ESUM_X2(a0_, a1_, e01_) do { \
    const float128 _t = v_f32_add_x2_b((e01_), 8.0f, 8.0f); \
    (a0_) = v_i32_add_b((a0_), *(const int64*)&_t.v1); \
    (a1_) = v_i32_add_b((a1_), *(const int64*)&_t.v2); \
} while (0)

#include "qsa_sum.h"

// 32 * 256 B = 8 KiB VLM (K_len <= 2,048), holds scaled scores (Pass 1->2) then exp * vs_g (Pass 2->3).
__local__ float64 S_VLM[32];

void main(tensor scores, tensor cursor, tensor q_scale_in, tensor ks_g_in, tensor vs_g_in,
          tensor P_fp8, tensor stats, int coff, int attn_scale_bits)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 l16 = (lid8 >> 2) & 15;
    const uchar256 P8 = xor_pat(l16, 8), P4 = xor_pat(l16, 4), P2 = xor_pat(l16, 2), P1 = xor_pat(l16, 1);
    const int64 lane = (int64)read_lane_id_4b_b();
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int K_len = get_dim_size(scores, 0);
    const int H_q = get_dim_size(scores, 1);
    const int ks_rows = get_dim_size(ks_g_in, 1);
    const float scale = *(const float*)&attn_scale_bits;
    const float NEG = -1e30f;
    const minifloat256 zf8 = 0;

    const int pp_end = idx[0] + isz[0];
    int t = (isz[0] > 0) ? (idx[0] / H_q) : 0;
    int h = (isz[0] > 0) ? (idx[0] - t * H_q) : 0;

    for (int pp = idx[0]; pp < pp_end; ++pp) {
        const int kt = (ks_rows == 1) ? 0 : t;
        const int p = cur + t;
        const int nvalid = (p + 1 < K_len) ? (p + 1) : K_len;
        const int jF = nvalid & ~127;
        const int jF512 = jF & ~511;
        const int jA = (nvalid + 127) & ~127;
        const int jA256 = (nvalid + 255) & ~255;

        const float64 q_eff = v_f32_ld_tnsr_b((int5){0, h, t, 0, 0}, q_scale_in) * scale;

        int5 c = {0, h, t, 0, 0};
        int5 kc = {0, kt, 0, 0, 0};
        float64 m0 = NEG, m1 = NEG, m2 = NEG, m3 = NEG;

        // Pass 1: 512-elem SW_L0CS scores + ks_g_in, exact (scores * q_eff) * ks_g_in via x2, VLM cache.
        for (int j = 0; j < jF512; j += 512) {
            const int v = j >> 6;
            c[0] = j;       kc[0] = j;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k0 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 64;  kc[0] = j + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k1 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 128; kc[0] = j + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k2 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 192; kc[0] = j + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k3 = v_f32_ld_tnsr_b(kc, ks_g_in);
            const float128 x01 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), q_eff, q_eff), k0, k1);
            const float128 x23 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l2, l3), q_eff, q_eff), k2, k3);
            c[0] = j + 256; kc[0] = j + 256; const float64 l4 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k4 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 320; kc[0] = j + 320; const float64 l5 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k5 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 384; kc[0] = j + 384; const float64 l6 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k6 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 448; kc[0] = j + 448; const float64 l7 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k7 = v_f32_ld_tnsr_b(kc, ks_g_in);
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            S_VLM[v + 2] = x23.v1; S_VLM[v + 3] = x23.v2;
            m0 = v_f32_max_b(m0, x01.v1); m1 = v_f32_max_b(m1, x01.v2);
            m2 = v_f32_max_b(m2, x23.v1); m3 = v_f32_max_b(m3, x23.v2);
            const float128 x45 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l4, l5), q_eff, q_eff), k4, k5);
            const float128 x67 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l6, l7), q_eff, q_eff), k6, k7);
            S_VLM[v + 4] = x45.v1; S_VLM[v + 5] = x45.v2;
            S_VLM[v + 6] = x67.v1; S_VLM[v + 7] = x67.v2;
            m0 = v_f32_max_b(m0, x45.v1); m1 = v_f32_max_b(m1, x45.v2);
            m2 = v_f32_max_b(m2, x67.v1); m3 = v_f32_max_b(m3, x67.v2);
        }
        for (int j = jF512; j < jF; j += 128) {
            c[0] = j;      kc[0] = j;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k0 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = j + 64; kc[0] = j + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k1 = v_f32_ld_tnsr_b(kc, ks_g_in);
            const float128 x01 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), q_eff, q_eff), k0, k1);
            const int v = j >> 6;
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            m0 = v_f32_max_b(m0, x01.v1); m1 = v_f32_max_b(m1, x01.v2);
        }
        if (jF < jA) {
            c[0] = jF;      kc[0] = jF;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k0 = v_f32_ld_tnsr_b(kc, ks_g_in);
            c[0] = jF + 64; kc[0] = jF + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k1 = v_f32_ld_tnsr_b(kc, ks_g_in);
            const float128 x01 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), q_eff, q_eff), k0, k1);
            const int v = jF >> 6;
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            m0 = v_f32_max_b(m0, v_f32_sel_less_i32_b(lane + jF, nvalid, x01.v1, NEG));
            m1 = v_f32_max_b(m1, v_f32_sel_less_i32_b(lane + jF + 64, nvalid, x01.v2, NEG));
        }
        const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), P8, P4, P2, P1);

        // Pass 2: 4-pair EXPD_X2_512 + ESUM_X2 + spill-free vs_g_in fold into VLM + pmax tracking.
        int64 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int steps = 0;
        float64 pmax0 = 0.0f, pmax1 = 0.0f;
        for (int j = 0; j < jF512; j += 512) {
            const int v = j >> 6;
            const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
            const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), m, m);
            const float128 d45 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 4], S_VLM[v + 5]), m, m);
            const float128 d67 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 6], S_VLM[v + 7]), m, m);
            float128 e01, e23, e45, e67;
            EXPD_X2_512(d01, d23, d45, d67, e01, e23, e45, e67);
            ESUM_X2(a0, a1, e01); ESUM_X2(a2, a3, e23);
            ESUM_X2(a0, a1, e45); ESUM_X2(a2, a3, e67);
            steps += 8;
            {
                kc[0] = j;      const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_g_in);
                kc[0] = j + 64; const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_g_in);
                const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
                S_VLM[v + 0] = pv01.v1; S_VLM[v + 1] = pv01.v2;
                pmax0 = v_f32_max_b(pmax0, pv01.v1); pmax1 = v_f32_max_b(pmax1, pv01.v2);
            }
            {
                kc[0] = j + 128; const float64 vs2 = v_f32_ld_tnsr_b(kc, vs_g_in);
                kc[0] = j + 192; const float64 vs3 = v_f32_ld_tnsr_b(kc, vs_g_in);
                const float128 pv23 = v_f32_mul_x2_b(e23, vs2, vs3);
                S_VLM[v + 2] = pv23.v1; S_VLM[v + 3] = pv23.v2;
                pmax0 = v_f32_max_b(pmax0, pv23.v1); pmax1 = v_f32_max_b(pmax1, pv23.v2);
            }
            {
                kc[0] = j + 256; const float64 vs4 = v_f32_ld_tnsr_b(kc, vs_g_in);
                kc[0] = j + 320; const float64 vs5 = v_f32_ld_tnsr_b(kc, vs_g_in);
                const float128 pv45 = v_f32_mul_x2_b(e45, vs4, vs5);
                S_VLM[v + 4] = pv45.v1; S_VLM[v + 5] = pv45.v2;
                pmax0 = v_f32_max_b(pmax0, pv45.v1); pmax1 = v_f32_max_b(pmax1, pv45.v2);
            }
            {
                kc[0] = j + 384; const float64 vs6 = v_f32_ld_tnsr_b(kc, vs_g_in);
                kc[0] = j + 448; const float64 vs7 = v_f32_ld_tnsr_b(kc, vs_g_in);
                const float128 pv67 = v_f32_mul_x2_b(e67, vs6, vs7);
                S_VLM[v + 6] = pv67.v1; S_VLM[v + 7] = pv67.v2;
                pmax0 = v_f32_max_b(pmax0, pv67.v1); pmax1 = v_f32_max_b(pmax1, pv67.v2);
            }
        }
        int j = jF512;
        if (j + 256 <= jF) {
            const int v = j >> 6;
            const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
            const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), m, m);
            float128 e01, e23;
            EXPD_X2_256(d01, d23, e01, e23);
            ESUM_X2(a0, a1, e01); ESUM_X2(a2, a3, e23);
            steps += 4;
            kc[0] = j;       const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_g_in);
            kc[0] = j + 64;  const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_g_in);
            kc[0] = j + 128; const float64 vs2 = v_f32_ld_tnsr_b(kc, vs_g_in);
            kc[0] = j + 192; const float64 vs3 = v_f32_ld_tnsr_b(kc, vs_g_in);
            const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
            const float128 pv23 = v_f32_mul_x2_b(e23, vs2, vs3);
            S_VLM[v + 0] = pv01.v1; S_VLM[v + 1] = pv01.v2;
            S_VLM[v + 2] = pv23.v1; S_VLM[v + 3] = pv23.v2;
            pmax0 = v_f32_max_b(pmax0, pv01.v1); pmax1 = v_f32_max_b(pmax1, pv01.v2);
            pmax0 = v_f32_max_b(pmax0, pv23.v1); pmax1 = v_f32_max_b(pmax1, pv23.v2);
            j += 256;
        }
        if (j < jF) {
            const int v = j >> 6;
            const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
            float128 e01;
            EXPD_X2_128(d01, e01);
            ESUM_X2(a0, a1, e01);
            steps += 2;
            kc[0] = j;      const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_g_in);
            kc[0] = j + 64; const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_g_in);
            const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
            S_VLM[v + 0] = pv01.v1; S_VLM[v + 1] = pv01.v2;
            pmax0 = v_f32_max_b(pmax0, pv01.v1); pmax1 = v_f32_max_b(pmax1, pv01.v2);
        }
        if (jF < jA) {
            const int v = jF >> 6;
            const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
            float128 e01;
            EXPD_X2_128(d01, e01);
            e01.v1 = v_f32_sel_less_i32_b(lane + jF, nvalid, e01.v1, 0.f);
            e01.v2 = v_f32_sel_less_i32_b(lane + jF + 64, nvalid, e01.v2, 0.f);
            ESUM_X2(a0, a1, e01);
            steps += 2;
            kc[0] = jF;      const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_g_in);
            kc[0] = jF + 64; const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_g_in);
            const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
            S_VLM[v + 0] = pv01.v1; S_VLM[v + 1] = pv01.v2;
            pmax0 = v_f32_max_b(pmax0, pv01.v1); pmax1 = v_f32_max_b(pmax1, pv01.v2);
        }
        if (jA < jA256 && jA256 <= K_len) {
            const int v = jA >> 6;
            S_VLM[v + 0] = 0.0f;
            S_VLM[v + 1] = 0.0f;
        }

        const int64 asum = v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3));
        const float64 s = ESUM_END(asum, steps, P8, P4, P2, P1);
        const float64 pmax = REDUCE_MAX64(v_f32_max_b(pmax0, pmax1), P8, P4, P2, P1);
        float64 psc, pisc;
        UE8M0_240_FROM_MAX(pmax, psc, pisc);

        // Pass 3: quantize VLM pv[0..jA) * pisc into LINEAR fp8_143 P_fp8, zero tail [jA..K_len).
        // Hardware dim0 == K_len culling writes exactly [oj, min(oj+256, K_len)) with partialStore == 0x0000!
        const int j256_end = (jA256 <= K_len) ? jA256 : (K_len & ~255);
        const int j512_end = j256_end & ~511;
        int oj = 0;
        for (; oj < j512_end; oj += 512) {
            const int v = oj >> 6;
            const float128 p01 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), pisc, pisc);
            const float128 p23 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), pisc, pisc);
            const float128 p45 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 4], S_VLM[v + 5]), pisc, pisc);
            const float128 p67 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 6], S_VLM[v + 7]), pisc, pisc);
            float256 fp0; fp0.v1 = p01.v1; fp0.v2 = p01.v2; fp0.v3 = p23.v1; fp0.v4 = p23.v2;
            float256 fp1; fp1.v1 = p45.v1; fp1.v2 = p45.v2; fp1.v3 = p67.v1; fp1.v4 = p67.v2;
            int5 oc = {oj, h, t, 0, 0};
            v_f8_st_tnsr(oc, P_fp8, convert_float256_to_minifloat256(fp0, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            oc[0] = oj + 256;
            v_f8_st_tnsr(oc, P_fp8, convert_float256_to_minifloat256(fp1, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
        if (oj < j256_end) {
            const int v = oj >> 6;
            const float128 p01 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), pisc, pisc);
            const float128 p23 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), pisc, pisc);
            float256 fp; fp.v1 = p01.v1; fp.v2 = p01.v2; fp.v3 = p23.v1; fp.v4 = p23.v2;
            v_f8_st_tnsr((int5){oj, h, t, 0, 0}, P_fp8, convert_float256_to_minifloat256(fp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            oj += 256;
        }
        // Handle K_len % 256 == 128 tail when jA == K_len: standard ST_TNSR hardware-culls >= dim0 == K_len!
        if (oj < jA) {
            const int v = oj >> 6;
            const float128 p01 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), pisc, pisc);
            float256 fp; fp.v1 = p01.v1; fp.v2 = p01.v2; fp.v3 = 0.0f; fp.v4 = 0.0f;
            v_f8_st_tnsr((int5){oj, h, t, 0, 0}, P_fp8, convert_float256_to_minifloat256(fp, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            oj += 128;
        }
        for (; oj < K_len; oj += 256) {
            v_f8_st_tnsr((int5){oj, h, t, 0, 0}, P_fp8, zf8);
        }

        const float64 s_eff = v_f32_sel_grt_f32_b(pmax, 1e-30f, s * pisc, s);
        int5 sc = {0, 0, h, t, 0};
        v_f32_st_tnsr(sc, stats, m);
        sc[1] = 1;
        v_f32_st_tnsr(sc, stats, s_eff);

        if (++h == H_q) { h = 0; ++t; }
    }
}

#else
#error "Select MODE_Q_QUANT, MODE_GATHER_FP8_MME, MODE_KV_REPACK_FP8, or MODE_SOFTMAX_FP8"
#endif
