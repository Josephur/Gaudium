// dsa_contig_kv_gaudi2.c: clean-room Gaudi 2 TPC kernels for opt-in Exact-Mask Contiguous-KV DSA
// (GAUDIUM_NEMO_DSA_CONTIG_KV=1, 2,048 < kv_len <= 8,192).
//
// Eliminates dsa_gather completely while keeping the exact top-2,048 selection (out_pos {K_top, T})
// with zero quality approximation:
//   - Builds the exact K_len-bit selection mask ONCE per token t using a 3-stage software-pipelined
//     4-stream auto-increment ld_g (s_i32_ld_g_inc) into 4 independent no-alias 1 KiB SLM banks
//     (MASK_BM0..3[256] = 4 KiB SLM, with & 0x3FC bounds-clamped predicated s_u32_ld_l/s_u32_st_l
//     and amortized zero-clearing during merge), then partitions [0, K_len) into compact
//     ACTIVE_BLK / ZERO_BLK lists (256 B SLM) and materializes per-64-key MASK_VP[128] (4 KiB VLM)
//     amortized across all query heads handled by this TPC core.
//   - Processes active 256-key blocks in zero-branch hardware loops using Gaudi 2 128-wide x2
//     dual-issue F32 VPU instructions (v_f32_*_x2_b, v_f32_madd_x2_vvsv_b) and EXP_MAGIC rounding
//     for bit-exact m, s, and selected P vs gathered dsa_softmax*.
//   - Explicitly predicates unselected lanes via MASK_VP before storing into S_VLM and before
//     multiplying by vs_dense so poisoned NaN/Inf values in unwritten/unselected slots never leak.
//   - Uses 36 KiB VLM (S_VLM[128] + MASK_VP[128] <= 80 KiB Large VLM), 4,352 B SLM (<= 16 KiB),
//     0 SFU lookups, 0 ST_TNSR_SQZ, 0 ST_TNSR_PARTIAL (partialStore == 0 in .tpc_metadata),
//     0 RMW stores (rmwStore == 0), and 0 scalar st_g.
//
// Builds:
//   -DMODE_MASKED_BF16 (dsa_softmax_masked_bf16_gaudi2.o, K_len % 128 == 0, <= 8,192):
//     in0 scores f32 {K_len, H_q, T}, in1 cursor i32 {1}, in2 out_pos i32 {K_top, T}
//     out0 P bf16 {K_len, H_q, T}, out1 stats f32 {64, 2, H_q, T}
//     scalars: coff, attn_scale_bits, HS. Index space 2D: {T, HS}.
//
//   -DMODE_MASKED_FP8 (dsa_softmax_masked_fp8_gaudi2.o, K_len % 256 == 0, <= 8,192):
//     in0 scores f32 {K_len, H_q, T}, in1 cursor i32 {1}, in2 out_pos i32 {K_top, T},
//     in3 q_scale f32 {64, H_q, T}, in4 ks_dense f32 {K_len, 1}, in5 vs_dense f32 {K_len, 1}
//     out0 P_fp8 fp8 {K_len, H_q, T}, out1 stats f32 {64, 2, H_q, T}
//     scalars: coff, attn_scale_bits, HS. Index space 2D: {T, HS}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) \
    v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); \
    _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, _a)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, _a)); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

static inline float128 mk_f128(float64 a, float64 b) {
    float128 r;
    r.v1 = a;
    r.v2 = b;
    return r;
}

// 1.5 * 2^23: IEEE-754 RNE magic constant for exact integer rounding on [-126, 126];
// low 23 bits of (x + EXP_MAGIC) hold the two's-complement signed integer round_rne(x),
// so shl 23 directly yields the IEEE-754 exponent delta without nearbyint or f32->i32 convert.
#define EXP_MAGIC 12582912.0f

// 128-wide x2 dual-issue exp(d) for 1 active 256-key block (4 vectors = 2 float128 pairs).
#define EXPD_X2_1BLK(d01_, d23_, e01_, e23_) do { \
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

// 128-wide x2 dual-issue exp(d) for 2 active 256-key blocks (8 vectors = 4 float128 pairs).
#define EXPD_X2_2BLK(d01_, d23_, d45_, d67_, e01_, e23_, e45_, e67_) do { \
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

#define EXPD_X2_HALF(d01_, e01_) do { \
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

// 4 independent no-alias 1 KiB SLM banks (4,096 B) + active/zero lists (256 B) = 4,352 B <= 16 KiB SLM.
__local__ unsigned MASK_BM0[256];
__local__ unsigned MASK_BM1[256];
__local__ unsigned MASK_BM2[256];
__local__ unsigned MASK_BM3[256];
__local__ int ACTIVE_BLK[32];
__local__ int ZERO_BLK[32];
// 32 KiB VLM (scores/pv) + 4 KiB VLM (precomputed predicates) = 36 KiB <= 80 KiB Large VLM.
__local__ float64 S_VLM[128];
__local__ bool64 MASK_VP[128];

static inline void clear_mask_banks(int K_len) {
    const unsigned base0 = (unsigned)(&MASK_BM0[0]);
    const unsigned base1 = (unsigned)(&MASK_BM1[0]);
    const unsigned base2 = (unsigned)(&MASK_BM2[0]);
    const unsigned base3 = (unsigned)(&MASK_BM3[0]);
    const int n_words = (K_len + 31) >> 5;
#pragma nounroll
    for (int wi = 0; wi < n_words; ++wi) {
        const unsigned off = (unsigned)(wi << 2);
        s_u32_st_l(base0 + off, 0u);
        s_u32_st_l(base1 + off, 0u);
        s_u32_st_l(base2 + off, 0u);
        s_u32_st_l(base3 + off, 0u);
    }
}

// Requires MASK_BM0..3[0..n_words) to be all-zero on entry; clears them back to zero during merge.
// Returns (tail128_active << 16) | (n_zero << 8) | n_active.
static inline int build_mask_and_lists(tensor out_pos, int t, int K_top, int K_len, int lim, int fp8_mode) {
    const unsigned base0 = (unsigned)(&MASK_BM0[0]);
    const unsigned base1 = (unsigned)(&MASK_BM1[0]);
    const unsigned base2 = (unsigned)(&MASK_BM2[0]);
    const unsigned base3 = (unsigned)(&MASK_BM3[0]);

    if (lim > 0) {
        if (K_top >= 8 && (K_top & 7) == 0) {
            const int q_stride = K_top >> 2;
            const int n_pp = (q_stride >> 1) - 1;
            int5 c0 = {0, t, 0, 0, 0};
            int5 c1 = {q_stride, t, 0, 0, 0};
            int5 c2 = {q_stride << 1, t, 0, 0, 0};
            int5 c3 = {q_stride * 3, t, 0, 0, 0};
            int __global* a0 = (int __global*)gen_addr(c0, out_pos);
            int __global* a1 = (int __global*)gen_addr(c1, out_pos);
            int __global* a2 = (int __global*)gen_addr(c2, out_pos);
            int __global* a3 = (int __global*)gen_addr(c3, out_pos);

            // Prologue: load first 2 entries per stream, issue SLM loads for entry 0.
            int q0 = s_i32_ld_g_inc(&a0, 0, 0, 1, 0);
            int q1 = s_i32_ld_g_inc(&a1, 0, 0, 1, 0);
            int q2 = s_i32_ld_g_inc(&a2, 0, 0, 1, 0);
            int q3 = s_i32_ld_g_inc(&a3, 0, 0, 1, 0);
            int r0 = s_i32_ld_g_inc(&a0, 0, 0, 1, 0);
            int r1 = s_i32_ld_g_inc(&a1, 0, 0, 1, 0);
            int r2 = s_i32_ld_g_inc(&a2, 0, 0, 1, 0);
            int r3 = s_i32_ld_g_inc(&a3, 0, 0, 1, 0);
            bool pk0 = ((unsigned)q0 < (unsigned)lim), pk1 = ((unsigned)q1 < (unsigned)lim);
            bool pk2 = ((unsigned)q2 < (unsigned)lim), pk3 = ((unsigned)q3 < (unsigned)lim);
            unsigned pb0 = 1u << (q0 & 31), pb1 = 1u << (q1 & 31);
            unsigned pb2 = 1u << (q2 & 31), pb3 = 1u << (q3 & 31);
            unsigned pd0 = base0 + (((unsigned)(q0 >> 3)) & 0x3FCu);
            unsigned pd1 = base1 + (((unsigned)(q1 >> 3)) & 0x3FCu);
            unsigned pd2 = base2 + (((unsigned)(q2 >> 3)) & 0x3FCu);
            unsigned pd3 = base3 + (((unsigned)(q3 >> 3)) & 0x3FCu);
            unsigned po0 = s_u32_ld_l(pd0, 0, 0u, pk0, 0);
            unsigned po1 = s_u32_ld_l(pd1, 0, 0u, pk1, 0);
            unsigned po2 = s_u32_ld_l(pd2, 0, 0u, pk2, 0);
            unsigned po3 = s_u32_ld_l(pd3, 0, 0u, pk3, 0);

            // Ping-pong 3-stage software pipeline: 0 pure NOPs, 0 SP copies, 8 keys/iter.
#pragma nounroll
            for (int i = 0; i < n_pp; ++i) {
                const unsigned nv0 = po0 | pb0, nv1 = po1 | pb1, nv2 = po2 | pb2, nv3 = po3 | pb3;
                q0 = s_i32_ld_g_inc(&a0, 0, 0, 1, 0);
                q1 = s_i32_ld_g_inc(&a1, 0, 0, 1, 0);
                q2 = s_i32_ld_g_inc(&a2, 0, 0, 1, 0);
                q3 = s_i32_ld_g_inc(&a3, 0, 0, 1, 0);
                const bool qk0 = ((unsigned)r0 < (unsigned)lim), qk1 = ((unsigned)r1 < (unsigned)lim);
                const bool qk2 = ((unsigned)r2 < (unsigned)lim), qk3 = ((unsigned)r3 < (unsigned)lim);
                const unsigned qb0 = 1u << (r0 & 31), qb1 = 1u << (r1 & 31);
                const unsigned qb2 = 1u << (r2 & 31), qb3 = 1u << (r3 & 31);
                const unsigned qd0 = base0 + (((unsigned)(r0 >> 3)) & 0x3FCu);
                const unsigned qd1 = base1 + (((unsigned)(r1 >> 3)) & 0x3FCu);
                const unsigned qd2 = base2 + (((unsigned)(r2 >> 3)) & 0x3FCu);
                const unsigned qd3 = base3 + (((unsigned)(r3 >> 3)) & 0x3FCu);
                s_u32_st_l(pd0, nv0, 0, pk0, 0);
                s_u32_st_l(pd1, nv1, 0, pk1, 0);
                s_u32_st_l(pd2, nv2, 0, pk2, 0);
                s_u32_st_l(pd3, nv3, 0, pk3, 0);
                const unsigned qo0 = s_u32_ld_l(qd0, 0, 0u, qk0, 0);
                const unsigned qo1 = s_u32_ld_l(qd1, 0, 0u, qk1, 0);
                const unsigned qo2 = s_u32_ld_l(qd2, 0, 0u, qk2, 0);
                const unsigned qo3 = s_u32_ld_l(qd3, 0, 0u, qk3, 0);

                const unsigned mv0 = qo0 | qb0, mv1 = qo1 | qb1, mv2 = qo2 | qb2, mv3 = qo3 | qb3;
                r0 = s_i32_ld_g_inc(&a0, 0, 0, 1, 0);
                r1 = s_i32_ld_g_inc(&a1, 0, 0, 1, 0);
                r2 = s_i32_ld_g_inc(&a2, 0, 0, 1, 0);
                r3 = s_i32_ld_g_inc(&a3, 0, 0, 1, 0);
                pk0 = ((unsigned)q0 < (unsigned)lim); pk1 = ((unsigned)q1 < (unsigned)lim);
                pk2 = ((unsigned)q2 < (unsigned)lim); pk3 = ((unsigned)q3 < (unsigned)lim);
                pb0 = 1u << (q0 & 31); pb1 = 1u << (q1 & 31);
                pb2 = 1u << (q2 & 31); pb3 = 1u << (q3 & 31);
                pd0 = base0 + (((unsigned)(q0 >> 3)) & 0x3FCu);
                pd1 = base1 + (((unsigned)(q1 >> 3)) & 0x3FCu);
                pd2 = base2 + (((unsigned)(q2 >> 3)) & 0x3FCu);
                pd3 = base3 + (((unsigned)(q3 >> 3)) & 0x3FCu);
                s_u32_st_l(qd0, mv0, 0, qk0, 0);
                s_u32_st_l(qd1, mv1, 0, qk1, 0);
                s_u32_st_l(qd2, mv2, 0, qk2, 0);
                s_u32_st_l(qd3, mv3, 0, qk3, 0);
                po0 = s_u32_ld_l(pd0, 0, 0u, pk0, 0);
                po1 = s_u32_ld_l(pd1, 0, 0u, pk1, 0);
                po2 = s_u32_ld_l(pd2, 0, 0u, pk2, 0);
                po3 = s_u32_ld_l(pd3, 0, 0u, pk3, 0);
            }

            // Epilogue: commit final 2 entries per stream.
            s_u32_st_l(pd0, po0 | pb0, 0, pk0, 0);
            s_u32_st_l(pd1, po1 | pb1, 0, pk1, 0);
            s_u32_st_l(pd2, po2 | pb2, 0, pk2, 0);
            s_u32_st_l(pd3, po3 | pb3, 0, pk3, 0);
            const bool rk0 = ((unsigned)r0 < (unsigned)lim), rk1 = ((unsigned)r1 < (unsigned)lim);
            const bool rk2 = ((unsigned)r2 < (unsigned)lim), rk3 = ((unsigned)r3 < (unsigned)lim);
            const unsigned rd0 = base0 + (((unsigned)(r0 >> 3)) & 0x3FCu);
            const unsigned rd1 = base1 + (((unsigned)(r1 >> 3)) & 0x3FCu);
            const unsigned rd2 = base2 + (((unsigned)(r2 >> 3)) & 0x3FCu);
            const unsigned rd3 = base3 + (((unsigned)(r3 >> 3)) & 0x3FCu);
            s_u32_st_l(rd0, s_u32_ld_l(rd0, 0, 0u, rk0, 0) | (1u << (r0 & 31)), 0, rk0, 0);
            s_u32_st_l(rd1, s_u32_ld_l(rd1, 0, 0u, rk1, 0) | (1u << (r1 & 31)), 0, rk1, 0);
            s_u32_st_l(rd2, s_u32_ld_l(rd2, 0, 0u, rk2, 0) | (1u << (r2 & 31)), 0, rk2, 0);
            s_u32_st_l(rd3, s_u32_ld_l(rd3, 0, 0u, rk3, 0) | (1u << (r3 & 31)), 0, rk3, 0);
        } else {
            int5 c = {0, t, 0, 0, 0};
            int __global* a = (int __global*)gen_addr(c, out_pos);
#pragma nounroll
            for (int i = 0; i < K_top; ++i) {
                const int p0 = s_i32_ld_g_inc(&a, 0, 0, 1, 0);
                const bool ok0 = ((unsigned)p0 < (unsigned)lim);
                const unsigned d0 = base0 + (((unsigned)(p0 >> 3)) & 0x3FCu);
                s_u32_st_l(d0, s_u32_ld_l(d0, 0, 0u, ok0, 0) | (1u << (p0 & 31)), 0, ok0, 0);
            }
        }
    }

    // Merge 4 banks, clear MASK_BM0..3 back to zero for the next token, and materialize MASK_VP + lists.
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 bit_mask = v_i32_shl_b((int64)1, lane & 31);
    const int n_blk256 = K_len >> 8;
    int na = 0, nz = 0;
#pragma nounroll
    for (int bi = 0; bi < n_blk256; ++bi) {
        const unsigned off0 = (unsigned)(bi << 5);
        unsigned w[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned o = off0 + (unsigned)(k << 2);
            const unsigned b0 = s_u32_ld_l(base0 + o);
            const unsigned b1 = s_u32_ld_l(base1 + o);
            const unsigned b2 = s_u32_ld_l(base2 + o);
            const unsigned b3 = s_u32_ld_l(base3 + o);
            s_u32_st_l(base0 + o, 0u);
            s_u32_st_l(base1 + o, 0u);
            s_u32_st_l(base2 + o, 0u);
            s_u32_st_l(base3 + o, 0u);
            w[k] = (b0 | b1) | (b2 | b3);
        }
        const int j = bi << 8;
        if (((w[0] | w[1]) | (w[2] | w[3]) | (w[4] | w[5]) | (w[6] | w[7])) == 0u) {
            ZERO_BLK[nz++] = j;
            continue;
        }
        ACTIVE_BLK[na++] = j;
        const int v = bi << 2;
        MASK_VP[v + 0] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[0], (int)w[1]) & bit_mask, 0);
        MASK_VP[v + 1] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[2], (int)w[3]) & bit_mask, 0);
        MASK_VP[v + 2] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[4], (int)w[5]) & bit_mask, 0);
        MASK_VP[v + 3] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[6], (int)w[7]) & bit_mask, 0);
    }
    int tail_act = 0;
    if (!fp8_mode && (K_len & 128) != 0) {
        const unsigned off0 = (unsigned)(n_blk256 << 5);
        unsigned w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned o = off0 + (unsigned)(k << 2);
            const unsigned b0 = s_u32_ld_l(base0 + o);
            const unsigned b1 = s_u32_ld_l(base1 + o);
            const unsigned b2 = s_u32_ld_l(base2 + o);
            const unsigned b3 = s_u32_ld_l(base3 + o);
            s_u32_st_l(base0 + o, 0u);
            s_u32_st_l(base1 + o, 0u);
            s_u32_st_l(base2 + o, 0u);
            s_u32_st_l(base3 + o, 0u);
            w[k] = (b0 | b1) | (b2 | b3);
        }
        if (((w[0] | w[1]) | (w[2] | w[3])) != 0u) {
            tail_act = 1;
            const int v = n_blk256 << 2;
            MASK_VP[v + 0] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[0], (int)w[1]) & bit_mask, 0);
            MASK_VP[v + 1] = v_i32_cmp_neq_b(v_i32_sel_less_i32_b(lane, 32, (int)w[2], (int)w[3]) & bit_mask, 0);
        }
    }
    return (tail_act << 16) | (nz << 8) | na;
}

#if defined(MODE_MASKED_BF16)

void main(tensor scores, tensor cursor, tensor out_pos,
          tensor P, tensor stats, int coff, int attn_scale_bits, int HS)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int K_len = get_dim_size(scores, 0);
    const int H_q = get_dim_size(scores, 1);
    const int K_top = get_dim_size(out_pos, 0);
    const float scale = *(const float*)&attn_scale_bits;
    const int h_per_s = (H_q + HS - 1) / HS;
    const int j_tail128 = K_len & ~255;
    const int has_tail128 = (K_len & 128) != 0;

    clear_mask_banks(K_len);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t;
        const int lim = (p + 1 < K_len) ? (p + 1) : K_len;
        const int meta = build_mask_and_lists(out_pos, t, K_top, K_len, lim, 0);
        const int n_active = meta & 0xFF;
        const int n_zero = (meta >> 8) & 0xFF;
        const int tail_act = (meta >> 16) & 1;
        const int n_pairs = n_active >> 1;
        const int has_odd = n_active & 1;

        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int h0 = s * h_per_s;
            if (h0 >= H_q) continue;
            const int h1 = (h0 + h_per_s < H_q) ? (h0 + h_per_s) : H_q;
            for (int h = h0; h < h1; ++h) {
                int5 c = {0, h, t, 0, 0};
                float64 m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;

                // Pass 1: hardware-loop 2-active-block x2 pipelined max.
#pragma nounroll
                for (int pi = 0; pi < n_pairs; ++pi) {
                    const int ja = ACTIVE_BLK[(pi << 1) + 0];
                    const int jb = ACTIVE_BLK[(pi << 1) + 1];
                    const int va = ja >> 6, vb = jb >> 6;
                    c[0] = ja;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = ja + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = ja + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = ja + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = jb;       const float64 l4 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = jb + 64;  const float64 l5 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = jb + 128; const float64 l6 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = jb + 192; const float64 l7 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
                    const float128 x23 = v_f32_mul_x2_b(mk_f128(l2, l3), scale, scale);
                    const float128 x45 = v_f32_mul_x2_b(mk_f128(l4, l5), scale, scale);
                    const float128 x67 = v_f32_mul_x2_b(mk_f128(l6, l7), scale, scale);
                    const float64 mx0 = v_f32_mov_vb(-1e30f, 0, x01.v1, MASK_VP[va + 0], 1);
                    const float64 mx1 = v_f32_mov_vb(-1e30f, 0, x01.v2, MASK_VP[va + 1], 1);
                    const float64 mx2 = v_f32_mov_vb(-1e30f, 0, x23.v1, MASK_VP[va + 2], 1);
                    const float64 mx3 = v_f32_mov_vb(-1e30f, 0, x23.v2, MASK_VP[va + 3], 1);
                    const float64 mx4 = v_f32_mov_vb(-1e30f, 0, x45.v1, MASK_VP[vb + 0], 1);
                    const float64 mx5 = v_f32_mov_vb(-1e30f, 0, x45.v2, MASK_VP[vb + 1], 1);
                    const float64 mx6 = v_f32_mov_vb(-1e30f, 0, x67.v1, MASK_VP[vb + 2], 1);
                    const float64 mx7 = v_f32_mov_vb(-1e30f, 0, x67.v2, MASK_VP[vb + 3], 1);
                    S_VLM[va + 0] = mx0; S_VLM[va + 1] = mx1; S_VLM[va + 2] = mx2; S_VLM[va + 3] = mx3;
                    S_VLM[vb + 0] = mx4; S_VLM[vb + 1] = mx5; S_VLM[vb + 2] = mx6; S_VLM[vb + 3] = mx7;
                    m0 = v_f32_max_b(m0, v_f32_max_b(mx0, mx4));
                    m1 = v_f32_max_b(m1, v_f32_max_b(mx1, mx5));
                    m2 = v_f32_max_b(m2, v_f32_max_b(mx2, mx6));
                    m3 = v_f32_max_b(m3, v_f32_max_b(mx3, mx7));
                }
                if (has_odd) {
                    const int j = ACTIVE_BLK[n_active - 1];
                    const int v = j >> 6;
                    c[0] = j;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = j + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = j + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = j + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
                    const float128 x23 = v_f32_mul_x2_b(mk_f128(l2, l3), scale, scale);
                    const float64 mx0 = v_f32_mov_vb(-1e30f, 0, x01.v1, MASK_VP[v + 0], 1);
                    const float64 mx1 = v_f32_mov_vb(-1e30f, 0, x01.v2, MASK_VP[v + 1], 1);
                    const float64 mx2 = v_f32_mov_vb(-1e30f, 0, x23.v1, MASK_VP[v + 2], 1);
                    const float64 mx3 = v_f32_mov_vb(-1e30f, 0, x23.v2, MASK_VP[v + 3], 1);
                    S_VLM[v + 0] = mx0; S_VLM[v + 1] = mx1; S_VLM[v + 2] = mx2; S_VLM[v + 3] = mx3;
                    m0 = v_f32_max_b(m0, mx0); m1 = v_f32_max_b(m1, mx1);
                    m2 = v_f32_max_b(m2, mx2); m3 = v_f32_max_b(m3, mx3);
                }
                if (tail_act) {
                    const int v = j_tail128 >> 6;
                    c[0] = j_tail128;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    c[0] = j_tail128 + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                    const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
                    const float64 mx0 = v_f32_mov_vb(-1e30f, 0, x01.v1, MASK_VP[v + 0], 1);
                    const float64 mx1 = v_f32_mov_vb(-1e30f, 0, x01.v2, MASK_VP[v + 1], 1);
                    S_VLM[v + 0] = mx0; S_VLM[v + 1] = mx1;
                    m0 = v_f32_max_b(m0, mx0); m1 = v_f32_max_b(m1, mx1);
                }
                const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15;
                const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)),
                    xor_pat(l16, 8), xor_pat(l16, 4), xor_pat(l16, 2), xor_pat(l16, 1));

                // Pass 2a: hardware-loop 2-active-block x2 EXPD + ESUM + LINEAR BF16 stores.
                int64 a0 = 0, a1 = 0;
                int steps = 0;
                int5 oc = {0, h, t, 0, 0};
#pragma nounroll
                for (int pi = 0; pi < n_pairs; ++pi) {
                    const int ja = ACTIVE_BLK[(pi << 1) + 0];
                    const int jb = ACTIVE_BLK[(pi << 1) + 1];
                    const int va = ja >> 6, vb = jb >> 6;
                    const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[va + 0], S_VLM[va + 1]), m, m);
                    const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[va + 2], S_VLM[va + 3]), m, m);
                    const float128 d45 = v_f32_sub_x2_b(mk_f128(S_VLM[vb + 0], S_VLM[vb + 1]), m, m);
                    const float128 d67 = v_f32_sub_x2_b(mk_f128(S_VLM[vb + 2], S_VLM[vb + 3]), m, m);
                    float128 e01, e23, e45, e67;
                    EXPD_X2_2BLK(d01, d23, d45, d67, e01, e23, e45, e67);
                    e01.v1 = v_f32_mov_vb(0.0f, 0, e01.v1, MASK_VP[va + 0], 1);
                    e01.v2 = v_f32_mov_vb(0.0f, 0, e01.v2, MASK_VP[va + 1], 1);
                    e23.v1 = v_f32_mov_vb(0.0f, 0, e23.v1, MASK_VP[va + 2], 1);
                    e23.v2 = v_f32_mov_vb(0.0f, 0, e23.v2, MASK_VP[va + 3], 1);
                    e45.v1 = v_f32_mov_vb(0.0f, 0, e45.v1, MASK_VP[vb + 0], 1);
                    e45.v2 = v_f32_mov_vb(0.0f, 0, e45.v2, MASK_VP[vb + 1], 1);
                    e67.v1 = v_f32_mov_vb(0.0f, 0, e67.v1, MASK_VP[vb + 2], 1);
                    e67.v2 = v_f32_mov_vb(0.0f, 0, e67.v2, MASK_VP[vb + 3], 1);
                    ESUM_X2(a0, a1, e01); ESUM_X2(a0, a1, e23);
                    ESUM_X2(a0, a1, e45); ESUM_X2(a0, a1, e67);
                    steps += 8;
                    oc[0] = ja;       v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE));
                    oc[0] = ja + 128; v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e23, SW_LINEAR | SW_RHNE));
                    oc[0] = jb;       v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e45, SW_LINEAR | SW_RHNE));
                    oc[0] = jb + 128; v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e67, SW_LINEAR | SW_RHNE));
                }
                if (has_odd) {
                    const int j = ACTIVE_BLK[n_active - 1];
                    const int v = j >> 6;
                    const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
                    const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), m, m);
                    float128 e01, e23;
                    EXPD_X2_1BLK(d01, d23, e01, e23);
                    e01.v1 = v_f32_mov_vb(0.0f, 0, e01.v1, MASK_VP[v + 0], 1);
                    e01.v2 = v_f32_mov_vb(0.0f, 0, e01.v2, MASK_VP[v + 1], 1);
                    e23.v1 = v_f32_mov_vb(0.0f, 0, e23.v1, MASK_VP[v + 2], 1);
                    e23.v2 = v_f32_mov_vb(0.0f, 0, e23.v2, MASK_VP[v + 3], 1);
                    ESUM_X2(a0, a1, e01); ESUM_X2(a0, a1, e23);
                    steps += 4;
                    oc[0] = j;       v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE));
                    oc[0] = j + 128; v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e23, SW_LINEAR | SW_RHNE));
                }
                const bfloat128 zb = 0;
                if (has_tail128) {
                    oc[0] = j_tail128;
                    if (tail_act) {
                        const int v = j_tail128 >> 6;
                        const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
                        float128 e01;
                        EXPD_X2_HALF(d01, e01);
                        e01.v1 = v_f32_mov_vb(0.0f, 0, e01.v1, MASK_VP[v + 0], 1);
                        e01.v2 = v_f32_mov_vb(0.0f, 0, e01.v2, MASK_VP[v + 1], 1);
                        ESUM_X2(a0, a1, e01);
                        steps += 2;
                        v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE));
                    } else {
                        v_bf16_st_tnsr(oc, P, zb);
                    }
                }
                // Pass 2b: hardware-loop zero stores for all inactive + tail 256-blocks.
#pragma nounroll
                for (int zi = 0; zi < n_zero; ++zi) {
                    const int zj = ZERO_BLK[zi];
                    oc[0] = zj;       v_bf16_st_tnsr(oc, P, zb);
                    oc[0] = zj + 128; v_bf16_st_tnsr(oc, P, zb);
                }

                const int64 asum = v_i32_add_b(a0, a1);
                const uchar256 l16b = (read_lane_id_1b_b() >> 2) & 15;
                const float64 s_sum = (steps > 0) ? ESUM_END(asum, steps,
                    xor_pat(l16b, 8), xor_pat(l16b, 4), xor_pat(l16b, 2), xor_pat(l16b, 1)) : (float64)0.0f;
                int5 sc = {0, 0, h, t, 0};
                v_f32_st_tnsr(sc, stats, m);
                sc[1] = 1;
                v_f32_st_tnsr(sc, stats, s_sum);
            }
        }
    }
}

#elif defined(MODE_MASKED_FP8)

#define UE8M0_240_INV_FROM_MAX(a_, isc_) do { \
    const float64 _a = (a_); \
    const int64 _u = *(const int64*)&_a; \
    const int64 _e = v_i32_min_b(v_i32_max_b(v_i32_shr_b(_u + 0x0FFFFF, 23) - 7, 1), 254); \
    const int64 _ib = v_i32_shl_b(254 - _e, 23); \
    const float64 _if = *(const float64*)&_ib; \
    isc_ = v_f32_sel_grt_f32_b(_a, 1e-30f, _if, 0.0f); \
} while (0)

void main(tensor scores, tensor cursor, tensor out_pos, tensor q_scale,
          tensor ks_dense, tensor vs_dense, tensor P_fp8, tensor stats,
          int coff, int attn_scale_bits, int HS)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int cur = s_i32_ld_g(gen_addr(zc, cursor)) + coff;
    const int K_len = get_dim_size(scores, 0);
    const int H_q = get_dim_size(scores, 1);
    const int K_top = get_dim_size(out_pos, 0);
    const float scale = *(const float*)&attn_scale_bits;
    const int h_per_s = (H_q + HS - 1) / HS;

    clear_mask_banks(K_len);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int p = cur + t;
        const int lim = (p + 1 < K_len) ? (p + 1) : K_len;
        const int meta = build_mask_and_lists(out_pos, t, K_top, K_len, lim, 1);
        const int n_active = meta & 0xFF;
        const int n_zero = (meta >> 8) & 0xFF;
        const int n_pairs = n_active >> 1;
        const int has_odd = n_active & 1;

        for (int s = idx[1]; s < idx[1] + isz[1]; ++s) {
            const int h0 = s * h_per_s;
            if (h0 >= H_q) continue;
            const int h1 = (h0 + h_per_s < H_q) ? (h0 + h_per_s) : H_q;
            for (int h = h0; h < h1; ++h) {
                const float64 q_eff = v_f32_ld_tnsr_b((int5){0, h, t, 0, 0}, q_scale) * scale;
                int5 c = {0, h, t, 0, 0};
                int5 kc = {0, 0, 0, 0, 0};
                float64 m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;

                // Pass 1: hardware-loop 2-active-block x2 score restore + masked max.
#pragma nounroll
                for (int pi = 0; pi < n_pairs; ++pi) {
                    const int ja = ACTIVE_BLK[(pi << 1) + 0];
                    const int jb = ACTIVE_BLK[(pi << 1) + 1];
                    const int va = ja >> 6, vb = jb >> 6;
                    c[0] = ja;       kc[0] = ja;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k0 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = ja + 64;  kc[0] = ja + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k1 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = ja + 128; kc[0] = ja + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k2 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = ja + 192; kc[0] = ja + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k3 = v_f32_ld_tnsr_b(kc, ks_dense);
                    const float128 x01 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), q_eff, q_eff), k0, k1);
                    const float128 x23 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l2, l3), q_eff, q_eff), k2, k3);
                    c[0] = jb;       kc[0] = jb;       const float64 l4 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k4 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = jb + 64;  kc[0] = jb + 64;  const float64 l5 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k5 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = jb + 128; kc[0] = jb + 128; const float64 l6 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k6 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = jb + 192; kc[0] = jb + 192; const float64 l7 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k7 = v_f32_ld_tnsr_b(kc, ks_dense);
                    const float128 x45 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l4, l5), q_eff, q_eff), k4, k5);
                    const float128 x67 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l6, l7), q_eff, q_eff), k6, k7);
                    const float64 mx0 = v_f32_mov_vb(-1e30f, 0, x01.v1, MASK_VP[va + 0], 1);
                    const float64 mx1 = v_f32_mov_vb(-1e30f, 0, x01.v2, MASK_VP[va + 1], 1);
                    const float64 mx2 = v_f32_mov_vb(-1e30f, 0, x23.v1, MASK_VP[va + 2], 1);
                    const float64 mx3 = v_f32_mov_vb(-1e30f, 0, x23.v2, MASK_VP[va + 3], 1);
                    const float64 mx4 = v_f32_mov_vb(-1e30f, 0, x45.v1, MASK_VP[vb + 0], 1);
                    const float64 mx5 = v_f32_mov_vb(-1e30f, 0, x45.v2, MASK_VP[vb + 1], 1);
                    const float64 mx6 = v_f32_mov_vb(-1e30f, 0, x67.v1, MASK_VP[vb + 2], 1);
                    const float64 mx7 = v_f32_mov_vb(-1e30f, 0, x67.v2, MASK_VP[vb + 3], 1);
                    S_VLM[va + 0] = mx0; S_VLM[va + 1] = mx1; S_VLM[va + 2] = mx2; S_VLM[va + 3] = mx3;
                    S_VLM[vb + 0] = mx4; S_VLM[vb + 1] = mx5; S_VLM[vb + 2] = mx6; S_VLM[vb + 3] = mx7;
                    m0 = v_f32_max_b(m0, v_f32_max_b(mx0, mx4));
                    m1 = v_f32_max_b(m1, v_f32_max_b(mx1, mx5));
                    m2 = v_f32_max_b(m2, v_f32_max_b(mx2, mx6));
                    m3 = v_f32_max_b(m3, v_f32_max_b(mx3, mx7));
                }
                if (has_odd) {
                    const int j = ACTIVE_BLK[n_active - 1];
                    const int v = j >> 6;
                    c[0] = j;       kc[0] = j;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k0 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = j + 64;  kc[0] = j + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k1 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = j + 128; kc[0] = j + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k2 = v_f32_ld_tnsr_b(kc, ks_dense);
                    c[0] = j + 192; kc[0] = j + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS); const float64 k3 = v_f32_ld_tnsr_b(kc, ks_dense);
                    const float128 x01 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), q_eff, q_eff), k0, k1);
                    const float128 x23 = v_f32_mul_x2_b(v_f32_mul_x2_b(mk_f128(l2, l3), q_eff, q_eff), k2, k3);
                    const float64 mx0 = v_f32_mov_vb(-1e30f, 0, x01.v1, MASK_VP[v + 0], 1);
                    const float64 mx1 = v_f32_mov_vb(-1e30f, 0, x01.v2, MASK_VP[v + 1], 1);
                    const float64 mx2 = v_f32_mov_vb(-1e30f, 0, x23.v1, MASK_VP[v + 2], 1);
                    const float64 mx3 = v_f32_mov_vb(-1e30f, 0, x23.v2, MASK_VP[v + 3], 1);
                    S_VLM[v + 0] = mx0; S_VLM[v + 1] = mx1; S_VLM[v + 2] = mx2; S_VLM[v + 3] = mx3;
                    m0 = v_f32_max_b(m0, mx0); m1 = v_f32_max_b(m1, mx1);
                    m2 = v_f32_max_b(m2, mx2); m3 = v_f32_max_b(m3, mx3);
                }
                const uchar256 l16 = (read_lane_id_1b_b() >> 2) & 15;
                const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)),
                    xor_pat(l16, 8), xor_pat(l16, 4), xor_pat(l16, 2), xor_pat(l16, 1));

                // Pass 2: hardware-loop 2-active-block x2 EXPD + ESUM + post-EXPD vs_dense fold (0 VRF spills!).
                int64 a0 = 0, a1 = 0;
                int steps = 0;
                float64 pmax0 = 0.0f, pmax1 = 0.0f;
#pragma nounroll
                for (int pi = 0; pi < n_pairs; ++pi) {
                    const int ja = ACTIVE_BLK[(pi << 1) + 0];
                    const int jb = ACTIVE_BLK[(pi << 1) + 1];
                    const int va = ja >> 6, vb = jb >> 6;
                    const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[va + 0], S_VLM[va + 1]), m, m);
                    const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[va + 2], S_VLM[va + 3]), m, m);
                    const float128 d45 = v_f32_sub_x2_b(mk_f128(S_VLM[vb + 0], S_VLM[vb + 1]), m, m);
                    const float128 d67 = v_f32_sub_x2_b(mk_f128(S_VLM[vb + 2], S_VLM[vb + 3]), m, m);
                    float128 e01, e23, e45, e67;
                    EXPD_X2_2BLK(d01, d23, d45, d67, e01, e23, e45, e67);
                    const bool64 vp0 = MASK_VP[va + 0], vp1 = MASK_VP[va + 1];
                    const bool64 vp2 = MASK_VP[va + 2], vp3 = MASK_VP[va + 3];
                    e01.v1 = v_f32_mov_vb(0.0f, 0, e01.v1, vp0, 1);
                    e01.v2 = v_f32_mov_vb(0.0f, 0, e01.v2, vp1, 1);
                    e23.v1 = v_f32_mov_vb(0.0f, 0, e23.v1, vp2, 1);
                    e23.v2 = v_f32_mov_vb(0.0f, 0, e23.v2, vp3, 1);
                    ESUM_X2(a0, a1, e01); ESUM_X2(a0, a1, e23);
                    kc[0] = ja;       const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = ja + 64;  const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = ja + 128; const float64 vs2 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = ja + 192; const float64 vs3 = v_f32_ld_tnsr_b(kc, vs_dense);
                    const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
                    const float128 pv23 = v_f32_mul_x2_b(e23, vs2, vs3);
                    const float64 mp0 = v_f32_mov_vb(0.0f, 0, pv01.v1, vp0, 1);
                    const float64 mp1 = v_f32_mov_vb(0.0f, 0, pv01.v2, vp1, 1);
                    const float64 mp2 = v_f32_mov_vb(0.0f, 0, pv23.v1, vp2, 1);
                    const float64 mp3 = v_f32_mov_vb(0.0f, 0, pv23.v2, vp3, 1);
                    S_VLM[va + 0] = mp0; S_VLM[va + 1] = mp1; S_VLM[va + 2] = mp2; S_VLM[va + 3] = mp3;
                    pmax0 = v_f32_max_b(pmax0, v_f32_max_b(mp0, mp2));
                    pmax1 = v_f32_max_b(pmax1, v_f32_max_b(mp1, mp3));

                    const bool64 vp4 = MASK_VP[vb + 0], vp5 = MASK_VP[vb + 1];
                    const bool64 vp6 = MASK_VP[vb + 2], vp7 = MASK_VP[vb + 3];
                    e45.v1 = v_f32_mov_vb(0.0f, 0, e45.v1, vp4, 1);
                    e45.v2 = v_f32_mov_vb(0.0f, 0, e45.v2, vp5, 1);
                    e67.v1 = v_f32_mov_vb(0.0f, 0, e67.v1, vp6, 1);
                    e67.v2 = v_f32_mov_vb(0.0f, 0, e67.v2, vp7, 1);
                    ESUM_X2(a0, a1, e45); ESUM_X2(a0, a1, e67);
                    kc[0] = jb;       const float64 vs4 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = jb + 64;  const float64 vs5 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = jb + 128; const float64 vs6 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = jb + 192; const float64 vs7 = v_f32_ld_tnsr_b(kc, vs_dense);
                    const float128 pv45 = v_f32_mul_x2_b(e45, vs4, vs5);
                    const float128 pv67 = v_f32_mul_x2_b(e67, vs6, vs7);
                    const float64 mp4 = v_f32_mov_vb(0.0f, 0, pv45.v1, vp4, 1);
                    const float64 mp5 = v_f32_mov_vb(0.0f, 0, pv45.v2, vp5, 1);
                    const float64 mp6 = v_f32_mov_vb(0.0f, 0, pv67.v1, vp6, 1);
                    const float64 mp7 = v_f32_mov_vb(0.0f, 0, pv67.v2, vp7, 1);
                    S_VLM[vb + 0] = mp4; S_VLM[vb + 1] = mp5; S_VLM[vb + 2] = mp6; S_VLM[vb + 3] = mp7;
                    pmax0 = v_f32_max_b(pmax0, v_f32_max_b(mp4, mp6));
                    pmax1 = v_f32_max_b(pmax1, v_f32_max_b(mp5, mp7));
                    steps += 8;
                }
                if (has_odd) {
                    const int j = ACTIVE_BLK[n_active - 1];
                    const int v = j >> 6;
                    const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
                    const float128 d23 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), m, m);
                    float128 e01, e23;
                    EXPD_X2_1BLK(d01, d23, e01, e23);
                    const bool64 vp0 = MASK_VP[v + 0], vp1 = MASK_VP[v + 1];
                    const bool64 vp2 = MASK_VP[v + 2], vp3 = MASK_VP[v + 3];
                    e01.v1 = v_f32_mov_vb(0.0f, 0, e01.v1, vp0, 1);
                    e01.v2 = v_f32_mov_vb(0.0f, 0, e01.v2, vp1, 1);
                    e23.v1 = v_f32_mov_vb(0.0f, 0, e23.v1, vp2, 1);
                    e23.v2 = v_f32_mov_vb(0.0f, 0, e23.v2, vp3, 1);
                    ESUM_X2(a0, a1, e01); ESUM_X2(a0, a1, e23);
                    steps += 4;
                    kc[0] = j;       const float64 vs0 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = j + 64;  const float64 vs1 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = j + 128; const float64 vs2 = v_f32_ld_tnsr_b(kc, vs_dense);
                    kc[0] = j + 192; const float64 vs3 = v_f32_ld_tnsr_b(kc, vs_dense);
                    const float128 pv01 = v_f32_mul_x2_b(e01, vs0, vs1);
                    const float128 pv23 = v_f32_mul_x2_b(e23, vs2, vs3);
                    const float64 mp0 = v_f32_mov_vb(0.0f, 0, pv01.v1, vp0, 1);
                    const float64 mp1 = v_f32_mov_vb(0.0f, 0, pv01.v2, vp1, 1);
                    const float64 mp2 = v_f32_mov_vb(0.0f, 0, pv23.v1, vp2, 1);
                    const float64 mp3 = v_f32_mov_vb(0.0f, 0, pv23.v2, vp3, 1);
                    S_VLM[v + 0] = mp0; S_VLM[v + 1] = mp1; S_VLM[v + 2] = mp2; S_VLM[v + 3] = mp3;
                    pmax0 = v_f32_max_b(pmax0, v_f32_max_b(mp0, mp2));
                    pmax1 = v_f32_max_b(pmax1, v_f32_max_b(mp1, mp3));
                }

                const int64 asum = v_i32_add_b(a0, a1);
                const uchar256 l16b = (read_lane_id_1b_b() >> 2) & 15;
                const uchar256 P8 = xor_pat(l16b, 8), P4 = xor_pat(l16b, 4), P2 = xor_pat(l16b, 2), P1 = xor_pat(l16b, 1);
                const float64 s_sum = (steps > 0) ? ESUM_END(asum, steps, P8, P4, P2, P1) : (float64)0.0f;
                const float64 pmax = REDUCE_MAX64(v_f32_max_b(pmax0, pmax1), P8, P4, P2, P1);
                float64 pisc;
                UE8M0_240_INV_FROM_MAX(pmax, pisc);

                // Pass 3a: hardware-loop 2-active-block x2 FP8 quant + 256B stores.
                int5 oc = {0, h, t, 0, 0};
#pragma nounroll
                for (int pi = 0; pi < n_pairs; ++pi) {
                    const int ja = ACTIVE_BLK[(pi << 1) + 0];
                    const int jb = ACTIVE_BLK[(pi << 1) + 1];
                    const int va = ja >> 6, vb = jb >> 6;
                    const float128 p01 = v_f32_mul_x2_b(mk_f128(S_VLM[va + 0], S_VLM[va + 1]), pisc, pisc);
                    const float128 p23 = v_f32_mul_x2_b(mk_f128(S_VLM[va + 2], S_VLM[va + 3]), pisc, pisc);
                    const float128 p45 = v_f32_mul_x2_b(mk_f128(S_VLM[vb + 0], S_VLM[vb + 1]), pisc, pisc);
                    const float128 p67 = v_f32_mul_x2_b(mk_f128(S_VLM[vb + 2], S_VLM[vb + 3]), pisc, pisc);
                    float256 fpa, fpb;
                    fpa.v1 = p01.v1; fpa.v2 = p01.v2; fpa.v3 = p23.v1; fpa.v4 = p23.v2;
                    fpb.v1 = p45.v1; fpb.v2 = p45.v2; fpb.v3 = p67.v1; fpb.v4 = p67.v2;
                    oc[0] = ja; v_f8_st_tnsr(oc, P_fp8, convert_float256_to_minifloat256(fpa, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                    oc[0] = jb; v_f8_st_tnsr(oc, P_fp8, convert_float256_to_minifloat256(fpb, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                }
                if (has_odd) {
                    const int j = ACTIVE_BLK[n_active - 1];
                    const int v = j >> 6;
                    const float128 p01 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), pisc, pisc);
                    const float128 p23 = v_f32_mul_x2_b(mk_f128(S_VLM[v + 2], S_VLM[v + 3]), pisc, pisc);
                    float256 fpa;
                    fpa.v1 = p01.v1; fpa.v2 = p01.v2; fpa.v3 = p23.v1; fpa.v4 = p23.v2;
                    oc[0] = j; v_f8_st_tnsr(oc, P_fp8, convert_float256_to_minifloat256(fpa, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                }
                // Pass 3b: hardware-loop zero stores for all inactive + tail 256-blocks.
                const minifloat256 zf8 = 0;
#pragma nounroll
                for (int zi = 0; zi < n_zero; ++zi) {
                    oc[0] = ZERO_BLK[zi]; v_f8_st_tnsr(oc, P_fp8, zf8);
                }

                const float64 s_eff = v_f32_sel_grt_f32_b(pmax, 1e-30f, s_sum * pisc, s_sum);
                int5 sc = {0, 0, h, t, 0};
                v_f32_st_tnsr(sc, stats, m);
                sc[1] = 1;
                v_f32_st_tnsr(sc, stats, s_eff);
            }
        }
    }
}

#else
#error "Select MODE_MASKED_BF16 or MODE_MASKED_FP8"
#endif
