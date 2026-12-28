// dsa_softmax_gaudi2.c: sparse attention softmax over NemoChonk's K_top (2,048) gathered slots.
//
// Operands:
//   in0 scores f32 {K_top, H_q, T}: raw unscaled Q @ Kg^T (multiplied by attn_scale in-kernel)
//   in1 cursor i32 {1}
//   out0 P bf16 {K_top, H_q, T}: exp(score * attn_scale - m) at valid slots [0, min(p+1, K_top)),
//        0 elsewhere, in interleaved BF16 order matching dsa_gather's VPERM'd vg!
//   out1 stats f32 {64, 2, H_q, T}: [:, 0, h, t] = m, [:, 1, h, t] = s (exact fixed-point ESUM).
//
// Optimizations (0 bit diffs, 0 SFU LUTs, 0 partialStore/rmwStore/scalarSt/sqz):
//   - Caches scaled scores in 8 KiB VLM (S_VLM[32] for K_top <= 2,048) with use_vlm hoisted
//     outside Pass 1 and Pass 2 loops (0 branch in inner loop, 0 HBM score reads in Pass 2).
//   - 512-element Pass 1 + 4-pair 512-element lockstep EXPD_X2_512 (with 256-elem EXPD_X2_256
//     remainder so partial & non-512-aligned K_top also run fast with 0 spills).
//   - Incremental (t, h) tracking eliminates per-head integer division.
//
// Scalars: coff, attn_scale_bits (1/sqrt(256) = 0.0625f). Index space: {H_q * T}.

#define WRA MkWrA(0b11, 0b11, 0b11, 0b11)
#define MOVDG_ALL(a, s0, s1, s2, s3, inc) v_f32_mov_dual_group_all_b((a), 0xFFFFFFFF, s0, s1, s2, s3, WRA, (inc))
#define REDUCE_MAX64(a, P8, P4, P2, P1) ({ float64 _a = (a); float64 _r; \
    _r = MOVDG_ALL(_a, 1, 2, 3, 0, _a); _a = v_f32_max_b(_a, _r); _r = MOVDG_ALL(_a, 2, 3, 0, 1, _a); _a = v_f32_max_b(_a, _r); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P8, 0, 0)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P4, 0, 0)); \
    _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P2, 0, 0)); _a = v_f32_max_b(_a, v_f32_shuffle_b(_a, P1, 0, 0)); _a; })

static inline uchar256 xor_pat(uchar256 l16, int s) {
    uchar256 src = l16 ^ (unsigned char)s;
    return ((src & 7) | ((src >> 3) << 5)) | 0x80;
}

static inline float128 mk_f128(float64 a, float64 b) {
    float128 r; r.v1 = a; r.v2 = b; return r;
}

// 1.5 * 2^23: IEEE-754 RNE magic constant matching v_f32_nearbyint_b(..., SW_RHNE) bit-for-bit on [-87, 0].
#define EXP_MAGIC 12582912.0f

// 4-pair (512-element = 8-vector) lockstep EXPD using 128-wide x2 dual-issue VPU ops.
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

// 32 * 256 B = 8 KiB VLM (K_top <= 2,048), eliminates 100% of Pass 2 HBM score reads.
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
    const int K_top = get_dim_size(scores, 0);
    const int H_q = get_dim_size(scores, 1);
    const float scale = *(const float*)&attn_scale_bits;
    const float NEG = -1e30f;
    const bfloat128 zb = 0;
    const int use_vlm = (K_top <= 2048);

    const int pp_end = idx[0] + isz[0];
    int t = (isz[0] > 0) ? (idx[0] / H_q) : 0;
    int h = (isz[0] > 0) ? (idx[0] - t * H_q) : 0;

    for (int pp = idx[0]; pp < pp_end; ++pp) {
        const int p = cur + t;
        const int nvalid = (p + 1 < K_top) ? (p + 1) : K_top;
        const int jF = nvalid & ~127;
        const int jF512 = jF & ~511;
        const int jA = (nvalid + 127) & ~127;

        int5 c = {0, h, t, 0, 0};
        float64 m0 = NEG, m1 = NEG, m2 = NEG, m3 = NEG;
        int64 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int steps = 0;

        if (use_vlm) {
            // Pass 1 (VLM-cached): 512-elem SW_L0CS loads + x2 scale + VLM store.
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

            // Pass 2 (VLM-cached): 4-pair 512-elem EXPD_X2_512 + 256-elem EXPD_X2_256 + 128-elem tail.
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
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e01)); oc[0] = j + 128;
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e23)); oc[0] = j + 256;
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e45)); oc[0] = j + 384;
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e67));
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
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e01)); oc[0] = j + 128;
                v_bf16_st_tnsr(oc, P, v_convert_f32_to_bf16_all_b(e23));
                j += 256;
            }
            if (j < jF) {
                const int v = j >> 6;
                const float128 d01 = v_f32_sub_x2_b(mk_f128(S_VLM[v + 0], S_VLM[v + 1]), m, m);
                float128 e01;
                EXPD_X2_128(d01, e01);
                ESUM_X2(a0, a1, e01);
                steps += 2;
                v_bf16_st_tnsr((int5){j, h, t, 0, 0}, P, v_convert_f32_to_bf16_all_b(e01));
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
                v_bf16_st_tnsr((int5){jF, h, t, 0, 0}, P, v_convert_f32_to_bf16_all_b(e01));
            }
            for (int zj = jA; zj < K_top; zj += 128) {
                v_bf16_st_tnsr((int5){zj, h, t, 0, 0}, P, zb);
            }

            const int64 asum = v_i32_add_b(v_i32_add_b(a0, a1), v_i32_add_b(a2, a3));
            const float64 s = ESUM_END(asum, steps, P8, P4, P2, P1);
            int5 sc = {0, 0, h, t, 0};
            v_f32_st_tnsr(sc, stats, m);
            sc[1] = 1;
            v_f32_st_tnsr(sc, stats, s);
        } else {
            // Streaming fallback for K_top > 2,048.
            for (int j = 0; j < jF; j += 128) {
                c[0] = j;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                c[0] = j + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
                m0 = v_f32_max_b(m0, x01.v1); m1 = v_f32_max_b(m1, x01.v2);
            }
            if (jF < jA) {
                c[0] = jF;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                c[0] = jF + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                const float128 x01 = v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale);
                m0 = v_f32_max_b(m0, v_f32_sel_less_i32_b(lane + jF, nvalid, x01.v1, NEG));
                m1 = v_f32_max_b(m1, v_f32_sel_less_i32_b(lane + jF + 64, nvalid, x01.v2, NEG));
            }
            const float64 m = REDUCE_MAX64(v_f32_max_b(m0, m1), P8, P4, P2, P1);
            for (int j = 0; j < jF; j += 128) {
                c[0] = j;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                c[0] = j + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                const float128 d01 = v_f32_sub_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale), m, m);
                float128 e01;
                EXPD_X2_128(d01, e01);
                ESUM_X2(a0, a1, e01);
                steps += 2;
                v_bf16_st_tnsr((int5){j, h, t, 0, 0}, P, v_convert_f32_to_bf16_all_b(e01));
            }
            if (jF < jA) {
                c[0] = jF;      const float64 l0 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                c[0] = jF + 64; const float64 l1 = v_f32_ld_tnsr_b(c, scores, SW_L0CS);
                const float128 d01 = v_f32_sub_x2_b(v_f32_mul_x2_b(mk_f128(l0, l1), scale, scale), m, m);
                float128 e01;
                EXPD_X2_128(d01, e01);
                e01.v1 = v_f32_sel_less_i32_b(lane + jF, nvalid, e01.v1, 0.f);
                e01.v2 = v_f32_sel_less_i32_b(lane + jF + 64, nvalid, e01.v2, 0.f);
                ESUM_X2(a0, a1, e01);
                steps += 2;
                v_bf16_st_tnsr((int5){jF, h, t, 0, 0}, P, v_convert_f32_to_bf16_all_b(e01));
            }
            for (int zj = jA; zj < K_top; zj += 128) {
                v_bf16_st_tnsr((int5){zj, h, t, 0, 0}, P, zb);
            }
            const int64 asum = v_i32_add_b(a0, a1);
            const float64 s = ESUM_END(asum, steps, P8, P4, P2, P1);
            int5 sc = {0, 0, h, t, 0};
            v_f32_st_tnsr(sc, stats, m);
            sc[1] = 1;
            v_f32_st_tnsr(sc, stats, s);
        }

        if (++h == H_q) { h = 0; ++t; }
    }
}
