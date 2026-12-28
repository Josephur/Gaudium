// gaudium_mxfp4_mv_w1 / gaudium_mxfp4_mv_w2: direct TPC MXFP4 x BF16 routed-expert GEMV on packed HBM pools.
// Zero unpacked weight copy in HBM, bit-exact MXFP4->BF16 decode in VRF, exact BF16xBF16->FP32 accumulation.
// Reads the shared dispatch plan from gaudium_ik_w4_plan (or fused router plan).
//
// Builds:
//   -DW1     (mxfp4_mv_w1): x bf16 {K, T}, plan i32 {1 + 5*KT}, codes u8 {256, K/2, NT, E}, scales u8 {256, K/32, NT, E}
//                           -> act bf16 {N, K_route, T} with fused clamped squared-ReLU (N = 256 * NT).
//                           Scalars: NT, M, KT, clamp_bits (f32 bits; e.g. 16.0f).
//   default  (mxfp4_mv_w2): act bf16 {K, K_route, T}, plan i32 {1 + 5*KT}, codes u8 {256, K/2, NT, E}, scales u8 {256, K/32, NT, E}
//                           -> y f32 {N, K_route, T} in deinterleaved-per-128 layout for gaudium_ik_w4_comb.
//                           Scalars: NT, M, KT.
// Index space: {NT * M} (each point processes tile tt = m % NT for experts j = m / NT, j += M).
#include "mxfp4_common.h"

__local__ uchar256 PAT16[32];

#define LDI(tn, c0) s_i32_ld_g(gen_addr(((int5){(c0), 0, 0, 0, 0}), tn))
#ifdef W1
#define XCOORD(col_, k_, t_) ((int5){(col_), (t_), 0, 0, 0})
#else
#define XCOORD(col_, k_, t_) ((int5){(col_), (k_), (t_), 0, 0})
#endif

#define MXFP4_CAT2(a, b) a##b
#define MXFP4_CAT(a, b) MXFP4_CAT2(a, b)

// Fast decode keeps the native byte conversion layout through the dot
// product. Interleave adjacent FP32 sums once after the last block.
static inline float64 interleave(float64 a, float64 b, int upper)
{
    const uchar256 src = (read_lane_id_1b_b() >> 3) & 15;
    const uchar256 pat = (src & 7) | ((src >> 3) << 5) | 0x80;
    const int64 odd = (int64)read_lane_id_4b_b() & 1;
    // Each destination group needs a separate source group.
    const float64 lo = upper ? v_f32_mov_dual_group_all_b(a, 0xFFFFFFFF, 2, 2, 3, 3, WRA, a)
                             : v_f32_mov_dual_group_all_b(a, 0xFFFFFFFF, 0, 0, 1, 1, WRA, a);
    const float64 hi = upper ? v_f32_mov_dual_group_all_b(b, 0xFFFFFFFF, 2, 2, 3, 3, WRA, b)
                             : v_f32_mov_dual_group_all_b(b, 0xFFFFFFFF, 0, 0, 1, 1, WRA, b);
    return v_f32_sel_eq_i32_b(odd, 0, v_f32_shuffle_b(lo, pat, 0, lo), v_f32_shuffle_b(hi, pat, 0, hi));
}

#define NR 1
#include "mxfp4_mv_body.h"
#undef NR
#define NR 2
#include "mxfp4_mv_body.h"
#undef NR

#ifdef W1
void main(tensor x, tensor plan, tensor codes_lo, tensor codes_hi, tensor scales, tensor out, int NT, int M, int KT_packed, int clamp_bits)
#else
void main(tensor x, tensor plan, tensor codes_lo, tensor codes_hi, tensor scales, tensor out, int NT, int M, int KT_packed)
#endif
{
    const int fast_normal = (KT_packed >> 30) & 1;
    const int KT = KT_packed & 0x3FFFFFFF;
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const uchar256 lid8 = read_lane_id_1b_b();
    const uchar256 odd = lid8 & (unsigned char)1;
    for (int c = 0; c < 32; ++c) {
        PAT16[c] = (uchar256)((unsigned char)((2 * c) | 0x80)) + odd;
    }
    const uchar256 lut_fp8 = mxfp4_build_e2m1_fp8_lut();
#ifdef W1
    const float clamp_scale = *(const float*)&clamp_bits;
    const float inv_clamp_scale = 1.0f / clamp_scale;
#else
    const float clamp_scale = 0.0f;
    const float inv_clamp_scale = 0.0f;
#endif
    const int nblk = get_dim_size(scales, 1);
    const int E = get_dim_size(scales, 3);
    const int e_lo = get_dim_size(codes_lo, 3);
    const int U = LDI(plan, 0);
    const int m0 = off[0], m1 = off[0] + sz[0];
    int tt = m0 % NT, q = m0 / NT;
    for (int m = m0; m < m1; ++m) {
        for (int j = q; j < U; j += M) {
            const int slot = LDI(plan, 1 + 4 * j);
            const int n = LDI(plan, 2 + 4 * j);
            const int start = LDI(plan, 3 + 4 * j);
            if (slot < 0 || slot >= E) continue;
            for (int r0 = 0; r0 < n; r0 += 2) {
                const int nr = (n - r0) < 2 ? 1 : 2;
                const int rb = 1 + 4 * KT + start + r0;
                const int c0 = LDI(plan, rb);
                const int c1 = nr == 2 ? LDI(plan, rb + 1) : c0;
                const int t0 = c0 >> 4, k0 = c0 & 15;
                const int t1 = c1 >> 4, k1 = c1 & 15;
                if (nr == 1) {
                    run_rows_1(x, codes_lo, codes_hi, scales, out, lut_fp8, nblk, slot, e_lo, tt, t0, t1, k0, k1, fast_normal, clamp_scale, inv_clamp_scale);
                } else {
                    run_rows_2(x, codes_lo, codes_hi, scales, out, lut_fp8, nblk, slot, e_lo, tt, t0, t1, k0, k1, fast_normal, clamp_scale, inv_clamp_scale);
                }
            }
        }
        if (++tt == NT) { tt = 0; ++q; }
    }
}
