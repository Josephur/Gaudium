// dsa_attn_dense_gaudi2.c: clean-room Gaudi 2 TPC kernels for opt-in NemoChonk DSA
// dense short-context bypass (GAUDIUM_NEMO_DSA_DENSE_SHORT=1, ctx <= topk):
//
// Builds (0 SFU lookups, full 80 KiB Large VLM, 0 partialStore/rmwStore/scalarSt/sqz):
//   -DMODE_SOFTMAX_LINEAR (dsa_softmax_linear_gaudi2.o):
//     in0 scores f32 {K_len, H_q, T}: raw unscaled Q @ K^T (multiplied by attn_scale in-kernel)
//     in1 cursor i32 {1}
//     out0 P bf16 {K_len, H_q, T}: LINEAR BF16 exp(score * attn_scale - m) at valid slots
//          [0, min(p + 1, K_len)), 0 elsewhere (paired directly with contiguous linear V!).
//     out1 stats f32 {64, 2, H_q, T}: [:, 0, h, t] = m, [:, 1, h, t] = s (exact ESUM).
//     512-elem Pass 1 + 4-pair 512-elem EXPD_X2_512 + 256-elem EXPD_X2_256 + 8 KiB VLM.
//     Scalars: coff, attn_scale_bits. Index space: {H_q * T}.
//
//   -DMODE_KV_UNPACK_BF16 (dsa_kv_unpack_bf16_gaudi2.o):
//     in0 k_cache fp8 {256, Lmax}, in1 v_cache fp8 {256, Lmax}, in2 kv_scale f32 {4, Lmax},
//     in3 cursor i32 {1}
//     out0 k_dense bf16 {256, K_len}, out1 v_dense bf16 {256, K_len}
//     Branch-free valid/tail split + 4-row lockstep pipelined FP8->BF16 dequant.
//     Scalars: coff, rows. Index space: {K_len}.
//
//   -DMODE_KV_ZERO_TAIL_BF16 (dsa_kv_zero_tail_bf16_gaudi2.o):
//     in0 cursor i32 {1}
//     out0 k_cache bf16 {256, Lmax}, out1 v_cache bf16 {256, Lmax}
//     Zeroes unwritten future BF16 KV tail slots j in [cursor + coff + rows, K_len) in-place.
//     Scalars: coff, rows. Index space: {K_len}.

#if defined(MODE_SOFTMAX_LINEAR)

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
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

// 32 * 256 B = 8 KiB VLM (K_len <= 2,048), zero HBM re-read of scores in Pass 2.
__local__ float64 S_VLM[32];

void main(tensor scores, tensor cursor, tensor P, tensor stats, int coff, int attn_scale_bits)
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
    const float scale = *(const float*)&attn_scale_bits;
    const float NEG = -1e30f;
    const bfloat128 zb = 0;

    const int pp_end = idx[0] + isz[0];
    int t = (isz[0] > 0) ? (idx[0] / H_q) : 0;
    int h = (isz[0] > 0) ? (idx[0] - t * H_q) : 0;

    for (int pp = idx[0]; pp < pp_end; ++pp) {
        const int p = cur + t;
        const int nvalid = (p + 1 < K_len) ? (p + 1) : K_len;
        const int jF = nvalid & ~127;
        const int jF512 = jF & ~511;
        const int jA = (nvalid + 127) & ~127;

        int5 c = {0, h, t, 0, 0};
        float64 m0 = NEG, m1 = NEG, m2 = NEG, m3 = NEG;

        // Pass 1: read scores once from HBM (512-elem SW_L0CS), cache scaled scores in VLM, max-reduce.
        for (int j = 0; j < jF512; j += 512) {
            const int v = j >> 6;
            c[0] = j;       const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 64;  const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 128; const float64 l2 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 192; const float64 l3 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
            const float128 x23 = v_f32_mul_x2_b(mk_f128(l2, l3), scale, scale);
            c[0] = j + 256; const float64 l4 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 320; const float64 l5 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 384; const float64 l6 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 448; const float64 l7 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            S_VLM[v + 2] = x23.v1; S_VLM[v + 3] = x23.v2;
            m0 = v_f32_max_b(m0, x01.v1); m1 = v_f32_max_b(m1, x01.v2);
            m2 = v_f32_max_b(m2, x23.v1); m3 = v_f32_max_b(m3, x23.v2);
            const float128 x45 = v_f32_mul_x2_b(mk_f128(l4, l5), scale, scale);
            const float128 x67 = v_f32_mul_x2_b(mk_f128(l6, l7), scale, scale);
            S_VLM[v + 4] = x45.v1; S_VLM[v + 5] = x45.v2;
            S_VLM[v + 6] = x67.v1; S_VLM[v + 7] = x67.v2;
            m0 = v_f32_max_b(m0, x45.v1); m1 = v_f32_max_b(m1, x45.v2);
            m2 = v_f32_max_b(m2, x67.v1); m3 = v_f32_max_b(m3, x67.v2);
        }
        for (int j = jF512; j < jF; j += 128) {
            c[0] = j;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = j + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
            const int v = j >> 6;
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            m0 = v_f32_max_b(m0, x01.v1); m1 = v_f32_max_b(m1, x01.v2);
        }
        if (jF < jA) {
            c[0] = jF;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            c[0] = jF + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
            const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
            const int v = jF >> 6;
            S_VLM[v + 0] = x01.v1; S_VLM[v + 1] = x01.v2;
            m0 = v_f32_max_b(m0, v_f32_sel_less_i32_b(lane + jF, nvalid, x01.v1, NEG));
            m1 = v_f32_max_b(m1, v_f32_sel_less_i32_b(lane + jF + 64, nvalid, x01.v2, NEG));
        }
        const float64 m = REDUCE_MAX64(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)), P8, P4, P2, P1);

        // Pass 2: 4-pair 512-elem EXPD_X2_512 + 256-elem EXPD_X2_256 + LINEAR BF16 P store.
        int64 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int steps = 0;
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
            int5 oc = {j, h, t, 0, 0};
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE)); oc[0] = j + 128;
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e23, SW_LINEAR | SW_RHNE)); oc[0] = j + 256;
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e45, SW_LINEAR | SW_RHNE)); oc[0] = j + 384;
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e67, SW_LINEAR | SW_RHNE));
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
            int5 oc = {j, h, t, 0, 0};
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE)); oc[0] = j + 128;
            v_bf16_st_tnsr(oc, P, convert_float128_to_bfloat128(e23, SW_LINEAR | SW_RHNE));
            j += 256;
        }
        if (j < jF) {
            const int v = j >> 6;
            const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
            float128 e01;
            EXPD_X2_128(d01, e01);
            ESUM_X2(a0, a1, e01);
            steps += 2;
            v_bf16_st_tnsr((int5){j, h, t, 0, 0}, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE));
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
            v_bf16_st_tnsr((int5){jF, h, t, 0, 0}, P, convert_float128_to_bfloat128(e01, SW_LINEAR | SW_RHNE));
        }
        for (int zj = jA; zj < K_len; zj += 128) {
            v_bf16_st_tnsr((int5){zj, h, t, 0, 0}, P, zb);
        }

        const int64 asum = v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3));
        const float64 s = ESUM_END(asum, steps, P8, P4, P2, P1);
        int5 sc = {0, 0, h, t, 0};
        v_f32_st_tnsr(sc, stats, m);
        sc[1] = 1;
        v_f32_st_tnsr(sc, stats, s);

        if (++h == H_q) { h = 0; ++t; }
    }
}

#elif defined(MODE_KV_UNPACK_BF16)

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define ELEM(x_, pat_) v_f32_shuffle_b((x_), (pat_), 0, 0)

void main(tensor k_cache, tensor v_cache, tensor kv_scale, tensor cursor,
          tensor k_dense, tensor v_dense, int coff, int rows)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int n_written = s_i32_ld_g(gen_addr(zc, cursor)) + coff + rows;
    const uchar256 P0 = 0x80, P1 = 0x81, P2 = 0x82, P3 = 0x83;
    const bfloat128 zb = 0;

    const int j_start = idx[0];
    const int j_end = j_start + isz[0];
    int valid_end = (n_written < j_end) ? n_written : j_end;
    if (valid_end < j_start) valid_end = j_start;
    const int valid_end4 = j_start + ((valid_end - j_start) & ~3);

    int j = j_start;
    // Branch-free 4-row lockstep FP8->BF16 dequant (hides load/convert/mov_dg/shuffle/mul latency).
    for (; j < valid_end4; j += 4) {
        const int5 c0 = {0, j + 0, 0, 0, 0}, c1 = {0, j + 1, 0, 0, 0};
        const int5 c2 = {0, j + 2, 0, 0, 0}, c3 = {0, j + 3, 0, 0, 0};
        const minifloat256 rk0 = v_f8_ld_tnsr_b(c0, k_cache, SW_L0CS);
        const minifloat256 rv0 = v_f8_ld_tnsr_b(c0, v_cache, SW_L0CS);
        const float64      rs0 = v_f32_ld_tnsr_b(c0, kv_scale, SW_L0CS);
        const minifloat256 rk1 = v_f8_ld_tnsr_b(c1, k_cache, SW_L0CS);
        const minifloat256 rv1 = v_f8_ld_tnsr_b(c1, v_cache, SW_L0CS);
        const float64      rs1 = v_f32_ld_tnsr_b(c1, kv_scale, SW_L0CS);
        const minifloat256 rk2 = v_f8_ld_tnsr_b(c2, k_cache, SW_L0CS);
        const minifloat256 rv2 = v_f8_ld_tnsr_b(c2, v_cache, SW_L0CS);
        const float64      rs2 = v_f32_ld_tnsr_b(c2, kv_scale, SW_L0CS);
        const minifloat256 rk3 = v_f8_ld_tnsr_b(c3, k_cache, SW_L0CS);
        const minifloat256 rv3 = v_f8_ld_tnsr_b(c3, v_cache, SW_L0CS);
        const float64      rs3 = v_f32_ld_tnsr_b(c3, kv_scale, SW_L0CS);

        float128 sf0; sf0.v1 = rs0; sf0.v2 = rs0;
        float128 sf1; sf1.v1 = rs1; sf1.v2 = rs1;
        float128 sf2; sf2.v1 = rs2; sf2.v2 = rs2;
        float128 sf3; sf3.v1 = rs3; sf3.v2 = rs3;
        const float64 sp0 = (float64)v_convert_f32_to_bf16_all_b(sf0, SW_RHNE);
        const float64 sp1 = (float64)v_convert_f32_to_bf16_all_b(sf1, SW_RHNE);
        const float64 sp2 = (float64)v_convert_f32_to_bf16_all_b(sf2, SW_RHNE);
        const float64 sp3 = (float64)v_convert_f32_to_bf16_all_b(sf3, SW_RHNE);
        const float64 sd0 = v_f32_mov_dual_group_all_b(sp0, 0xFFFFFFFF, 0, 0, 0, 0, WRA, sp0);
        const float64 sd1 = v_f32_mov_dual_group_all_b(sp1, 0xFFFFFFFF, 0, 0, 0, 0, WRA, sp1);
        const float64 sd2 = v_f32_mov_dual_group_all_b(sp2, 0xFFFFFFFF, 0, 0, 0, 0, WRA, sp2);
        const float64 sd3 = v_f32_mov_dual_group_all_b(sp3, 0xFFFFFFFF, 0, 0, 0, 0, WRA, sp3);

        const bfloat256 kb0 = v_convert_f8_to_bf16_all_b(rk0);
        const bfloat256 vb0 = v_convert_f8_to_bf16_all_b(rv0);
        const bfloat256 kb1 = v_convert_f8_to_bf16_all_b(rk1);
        const bfloat256 vb1 = v_convert_f8_to_bf16_all_b(rv1);
        int5 o0 = c0, o1 = c1;
        v_bf16_st_tnsr(o0, k_dense, v_bf16_mul_b(kb0.v1, (bfloat128)ELEM(sd0, P0)));
        v_bf16_st_tnsr(o0, v_dense, v_bf16_mul_b(vb0.v1, (bfloat128)ELEM(sd0, P2)));
        o0[0] = 128;
        v_bf16_st_tnsr(o0, k_dense, v_bf16_mul_b(kb0.v2, (bfloat128)ELEM(sd0, P1)));
        v_bf16_st_tnsr(o0, v_dense, v_bf16_mul_b(vb0.v2, (bfloat128)ELEM(sd0, P3)));
        v_bf16_st_tnsr(o1, k_dense, v_bf16_mul_b(kb1.v1, (bfloat128)ELEM(sd1, P0)));
        v_bf16_st_tnsr(o1, v_dense, v_bf16_mul_b(vb1.v1, (bfloat128)ELEM(sd1, P2)));
        o1[0] = 128;
        v_bf16_st_tnsr(o1, k_dense, v_bf16_mul_b(kb1.v2, (bfloat128)ELEM(sd1, P1)));
        v_bf16_st_tnsr(o1, v_dense, v_bf16_mul_b(vb1.v2, (bfloat128)ELEM(sd1, P3)));

        const bfloat256 kb2 = v_convert_f8_to_bf16_all_b(rk2);
        const bfloat256 vb2 = v_convert_f8_to_bf16_all_b(rv2);
        const bfloat256 kb3 = v_convert_f8_to_bf16_all_b(rk3);
        const bfloat256 vb3 = v_convert_f8_to_bf16_all_b(rv3);
        int5 o2 = c2, o3 = c3;
        v_bf16_st_tnsr(o2, k_dense, v_bf16_mul_b(kb2.v1, (bfloat128)ELEM(sd2, P0)));
        v_bf16_st_tnsr(o2, v_dense, v_bf16_mul_b(vb2.v1, (bfloat128)ELEM(sd2, P2)));
        o2[0] = 128;
        v_bf16_st_tnsr(o2, k_dense, v_bf16_mul_b(kb2.v2, (bfloat128)ELEM(sd2, P1)));
        v_bf16_st_tnsr(o2, v_dense, v_bf16_mul_b(vb2.v2, (bfloat128)ELEM(sd2, P3)));
        v_bf16_st_tnsr(o3, k_dense, v_bf16_mul_b(kb3.v1, (bfloat128)ELEM(sd3, P0)));
        v_bf16_st_tnsr(o3, v_dense, v_bf16_mul_b(vb3.v1, (bfloat128)ELEM(sd3, P2)));
        o3[0] = 128;
        v_bf16_st_tnsr(o3, k_dense, v_bf16_mul_b(kb3.v2, (bfloat128)ELEM(sd3, P1)));
        v_bf16_st_tnsr(o3, v_dense, v_bf16_mul_b(vb3.v2, (bfloat128)ELEM(sd3, P3)));
    }
    for (; j < valid_end; ++j) {
        const int5 ac = {0, j, 0, 0, 0};
        int5 oc = ac;
        const minifloat256 rk = v_f8_ld_tnsr_b(ac, k_cache, SW_L0CS);
        const minifloat256 rv = v_f8_ld_tnsr_b(ac, v_cache, SW_L0CS);
        const float64 rs = v_f32_ld_tnsr_b(ac, kv_scale, SW_L0CS);
        float128 sf; sf.v1 = rs; sf.v2 = rs;
        const float64 sp = (float64)v_convert_f32_to_bf16_all_b(sf, SW_RHNE);
        const float64 sd = v_f32_mov_dual_group_all_b(sp, 0xFFFFFFFF, 0, 0, 0, 0, WRA, sp);
        const bfloat256 kb = v_convert_f8_to_bf16_all_b(rk);
        const bfloat256 vb = v_convert_f8_to_bf16_all_b(rv);
        v_bf16_st_tnsr(oc, k_dense, v_bf16_mul_b(kb.v1, (bfloat128)ELEM(sd, P0)));
        v_bf16_st_tnsr(oc, v_dense, v_bf16_mul_b(vb.v1, (bfloat128)ELEM(sd, P2)));
        oc[0] = 128;
        v_bf16_st_tnsr(oc, k_dense, v_bf16_mul_b(kb.v2, (bfloat128)ELEM(sd, P1)));
        v_bf16_st_tnsr(oc, v_dense, v_bf16_mul_b(vb.v2, (bfloat128)ELEM(sd, P3)));
    }
    for (; j < j_end; ++j) {
        int5 oc = {0, j, 0, 0, 0};
        v_bf16_st_tnsr(oc, k_dense, zb);
        v_bf16_st_tnsr(oc, v_dense, zb);
        oc[0] = 128;
        v_bf16_st_tnsr(oc, k_dense, zb);
        v_bf16_st_tnsr(oc, v_dense, zb);
    }
}

#elif defined(MODE_KV_ZERO_TAIL_BF16)

void main(tensor cursor, tensor k_cache_out, tensor v_cache_out, int coff, int rows)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int5 zc = {0, 0, 0, 0, 0};
    const int n_written = s_i32_ld_g(gen_addr(zc, cursor)) + coff + rows;
    const int j_end = idx[0] + isz[0];
    int j = idx[0] > n_written ? idx[0] : n_written;
    if (j >= j_end) return;
    const bfloat128 zb = 0;
    for (; j < j_end; ++j) {
        int5 oc = {0, j, 0, 0, 0};
        v_bf16_st_tnsr(oc, k_cache_out, zb);
        v_bf16_st_tnsr(oc, v_cache_out, zb);
        oc[0] = 128;
        v_bf16_st_tnsr(oc, k_cache_out, zb);
        v_bf16_st_tnsr(oc, v_cache_out, zb);
    }
}

#else
#error "Select MODE_SOFTMAX_LINEAR, MODE_KV_UNPACK_BF16, or MODE_KV_ZERO_TAIL_BF16"
#endif
