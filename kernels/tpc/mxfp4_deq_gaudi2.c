// gaudium_mxfp4_deq / gaudium_mxfp4_deq_sel: bit-exact MXFP4 unpack from packed tiled HBM pools
// into dense BLayout::Kn BF16 matrices for MME / CompactTrain.
//
// The packed code pool is passed as two halves (codes_lo for experts 0..e_lo, codes_hi for
// e_lo..E) so pools exceeding the Gaudi 2 2 GiB U8 tensor descriptor limit (e.g. Flash 422B at
// 2.625 GiB per pool) stay strictly within 32-bit signed TPC coordinates while keeping hardware
// SW_UNPCK_4_TO_8 nibble unpack.
//
//   in0  codes_lo u8   {256, K/2, tiles, e_lo}   packed 4-bit E2M1 codes for experts 0..e_lo
//   in1  codes_hi u8   {256, K/2, tiles, e_hi}   packed 4-bit E2M1 codes for experts e_lo..E
//   in2  scales   u8   {256, K/32, tiles, E}     UE8M0 scales (1 byte per 32 K-columns)
//   [in3 who      i32  {U}]                      (-DINDEXED only: expert id per output slot; <0 or >=E skipped)
//   out0 out      bf16 {N/P, K, U, P}            dense BLayout::Kn BF16 (N = 256 * tiles; P divides tiles)
//
// Index space (3D, balanced across all 24 TPC cores even for narrow N like w2 with 3 tiles):
//   all pieces (q_sel < 0):        {tiles, U, K/32}, writes out {N/P, K, U, P}
//   single piece q (q_sel = q):    {tiles / P, U, K/32}, writes piece q into out {N/P, K, U, 1}
//   -DINDEXED pair (out is 2*N/P wide): slots 0 and 1 side by side in out {2*N/P, K, 1, 1}
// Scalars:
//   default:   e_base, P_packed  (unpacks experts e_base .. e_base + U)
//   -DINDEXED: P_packed          (unpacks expert who[u] into slot u)
// P_packed layout:
//   bits [15:0]  = P (number of column pieces dividing tiles)
//   bits [29:16] = 0 for all pieces, or (q + 1) for single piece q
//   bit  [30]    = 1 iff host verified at upload that every scale byte in the pool is in [2, 252]
//                  (enables pure-vector LD_TNSR(UNPCK_4_TO_8) + mov_dg_all + shuffle +
//                   v_bf16_shuffle_b + v_bf16_mul_b: zero SW_LINEAR, zero FP8-to-BF16 convert,
//                   zero scalar HBM loads, bit-exact on all 16 x 251 = 4,016 normal pairs
//                   including -0.0 = 0x8000 via 1-op sel_eq; 0 runs pure-vector bit-exact
//                   mxfp4_scaled for all 4,096 pairs incl. 0/1/255).
//   bit  [31]    = 1 (with bit 30 = 1) for MME BF16 weight consumers: skips the 1-op -0.0
//                  sign restoration after v_bf16_mul_b (Gaudi 2 TPC mul.bf16 flushes -0.0 * s
//                  to +0.0, saving two selects per 256-BF16 column). Because
//                  Gaudi 2 MME BF16 FMA (fma_mul_add_tree_bf16_N8_K26_add_C_before_norm, RNE)
//                  initializes its FP32 accumulator to +0.0 and (+0.0) + (-0.0) = +0.0 in RNE,
//                  replacing -0.0 with +0.0 in a B weight produces bit-identical MME outputs.
#include "mxfp4_common.h"

// Load switches: omit SW_L0CS (real HL-225 silicon A/B measured -10% to -12% on HBM->HBM and
// tied/beat SW_L0CS on HBM->SRAM because adjacent UNPCK_4_TO_8/8_TO_16 128B half-line loads reuse
// the same 256B cache line in TPC L0).
#define MXFP4_CODE_LD_SW (SW_UNPACK | SW_UNPCK_4_TO_8)
#define MXFP4_SCALE_LD_SW (SW_UNPACK | SW_UNPCK_8_TO_16)

#define MXFP4_DEQ_COL_COMPUTE(u_, d0_, d1_, MME_ZERO) do { \
    const bfloat128 ub_ = mxfp4_undef_bf16(); \
    const uchar256 idx_ = (u_) | (unsigned char)0x80; \
    const uchar256 i0_ = mxfp4_indices(idx_, false); \
    const uchar256 i1_ = mxfp4_indices(idx_, true); \
    const bfloat128 e0_ = v_bf16_shuffle_b(lut_bf16, i0_, 0, ub_); \
    const bfloat128 e1_ = v_bf16_shuffle_b(lut_bf16, i1_, 0, ub_); \
    const bfloat128 m0_ = v_bf16_mul_b(e0_, sf1); \
    const bfloat128 m1_ = v_bf16_mul_b(e1_, sf2); \
    if (MME_ZERO) { \
        (d0_) = m0_; \
        (d1_) = m1_; \
    } else { \
        const ushort128 w0_ = v_u16_sel_eq_u16_b(*(const ushort128*)&e0_, (unsigned short)0x8000, (ushort128)0x8000, *(const ushort128*)&m0_); \
        const ushort128 w1_ = v_u16_sel_eq_u16_b(*(const ushort128*)&e1_, (unsigned short)0x8000, (ushort128)0x8000, *(const ushort128*)&m1_); \
        (d0_) = *(const bfloat128*)&w0_; \
        (d1_) = *(const bfloat128*)&w1_; \
    } \
} while (0)

#define MXFP4_DEQ_STORE_4COLS(s0_, s1_, s2_, s3_, s4_, s5_, s6_, s7_) do { \
    v_bf16_st_tnsr(oc0, out, (s0_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s1_)); oc1[1] += 1; \
    v_bf16_st_tnsr(oc0, out, (s2_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s3_)); oc1[1] += 1; \
    v_bf16_st_tnsr(oc0, out, (s4_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s5_)); oc1[1] += 1; \
    v_bf16_st_tnsr(oc0, out, (s6_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s7_)); oc1[1] += 1; \
} while (0)

// 3-stage manual software pipeline: LD(g+1) | VPU(g) | ST(g-1), 4 BF16 columns (8 bfloat128 stores)
// per iteration (real HL-225 silicon A/B winner over both `#pragma unroll 4` and
// `#pragma loop_unroll(4) taken` across every HBM->HBM and HBM->SRAM shape; `pipelined` is
// unsupported in tpc-clang 2.7.33). All 8 stores of group g-1 execute during group g's VPU work
// with zero VPU->ST scoreboard stalls, while all 4 loads of group g+1 prefetch 40+ cycles ahead.
#define MXFP4_DEQ_FAST_INNER(CODES_T, MME_ZERO) { \
    uchar256 p0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
    uchar256 p1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
    uchar256 p2 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
    uchar256 p3 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
    uchar256 n0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
    uchar256 n1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
    uchar256 n2 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
    uchar256 n3 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
    bfloat128 s0, s1, s2, s3, s4, s5, s6, s7; \
    MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p2, s4, s5, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p3, s6, s7, MME_ZERO); \
    p0 = n0; p1 = n1; p2 = n2; p3 = n3; \
    for (int g = 0; g < 6; ++g) { \
        const uchar256 q0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        const uchar256 q1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        const uchar256 q2 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        const uchar256 q3 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        MXFP4_DEQ_STORE_4COLS(s0, s1, s2, s3, s4, s5, s6, s7); \
        bfloat128 t0, t1, t2, t3, t4, t5, t6, t7; \
        MXFP4_DEQ_COL_COMPUTE(p0, t0, t1, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p1, t2, t3, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p2, t4, t5, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p3, t6, t7, MME_ZERO); \
        s0 = t0; s1 = t1; s2 = t2; s3 = t3; s4 = t4; s5 = t5; s6 = t6; s7 = t7; \
        p0 = q0; p1 = q1; p2 = q2; p3 = q3; \
    } \
    MXFP4_DEQ_STORE_4COLS(s0, s1, s2, s3, s4, s5, s6, s7); \
    MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p2, s4, s5, MME_ZERO); \
    MXFP4_DEQ_COL_COMPUTE(p3, s6, s7, MME_ZERO); \
    MXFP4_DEQ_STORE_4COLS(s0, s1, s2, s3, s4, s5, s6, s7); \
}

#define MXFP4_DEQ_FAST_BODY(CODES_T, MME_ZERO) \
    for (int ti = off[0]; ti < ti_end; ++ti) { \
        const int tt = tt_base + ti; \
        const int piece = q_sel >= 0 ? 0 : (tt / tp); \
        const int n0 = 256 * (tt % tp + (paired ? u * tp : 0)); \
        int5 sc0 = {0, off[2], tt, e, 0}; \
        int5 sc1 = {128, off[2], tt, e, 0}; \
        int5 cc0 = {0, 16 * off[2], tt, ce, 0}; \
        int5 cc1 = {128, 16 * off[2], tt, ce, 0}; \
        int5 oc0 = {n0, 32 * off[2], paired ? 0 : u, piece, 0}; \
        int5 oc1 = {n0 + 128, 32 * off[2], paired ? 0 : u, piece, 0}; \
        for (int b = off[2]; b < b_end; ++b) { \
            const ushort128 sh1 = (v_u16_ld_tnsr_b(sc0, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
            const ushort128 sh2 = (v_u16_ld_tnsr_b(sc1, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
            sc0[1] += 1; \
            sc1[1] += 1; \
            const bfloat128 sf1 = *(const bfloat128*)&sh1; \
            const bfloat128 sf2 = *(const bfloat128*)&sh2; \
            MXFP4_DEQ_FAST_INNER(CODES_T, MME_ZERO) \
        } \
    }

// Generic exact path for all 4,096 (code, scale) pairs including subnormals (s=0,1),
// overflow (s>=253), and NaN (s=255). Also uses LD_TNSR(UNPCK_8_TO_16) for scales and
// dual-group duplication plus byte shuffles for codes (no SW_LINEAR).
#define MXFP4_DEQ_GENERIC_COL(u_) do { \
    const uchar256 idx_ = (u_) | (unsigned char)0x80; \
    v_bf16_st_tnsr(oc0, out, mxfp4_scaled(mxfp4_indices(idx_, false), su1)); \
    v_bf16_st_tnsr(oc1, out, mxfp4_scaled(mxfp4_indices(idx_, true), su2)); \
    oc0[1] += 1; \
    oc1[1] += 1; \
} while (0)

#define MXFP4_DEQ_GENERIC_BODY(CODES_T) \
    for (int ti = off[0]; ti < ti_end; ++ti) { \
        const int tt = tt_base + ti; \
        const int piece = q_sel >= 0 ? 0 : (tt / tp); \
        const int n0 = 256 * (tt % tp + (paired ? u * tp : 0)); \
        int5 sc0 = {0, off[2], tt, e, 0}; \
        int5 sc1 = {128, off[2], tt, e, 0}; \
        int5 cc0 = {0, 16 * off[2], tt, ce, 0}; \
        int5 cc1 = {128, 16 * off[2], tt, ce, 0}; \
        int5 oc0 = {n0, 32 * off[2], paired ? 0 : u, piece, 0}; \
        int5 oc1 = {n0 + 128, 32 * off[2], paired ? 0 : u, piece, 0}; \
        for (int b = off[2]; b < b_end; ++b) { \
            const ushort128 su1 = v_u16_ld_tnsr_b(sc0, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF; \
            const ushort128 su2 = v_u16_ld_tnsr_b(sc1, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF; \
            sc0[1] += 1; \
            sc1[1] += 1; \
            _Pragma("unroll 2") \
            for (int q = 0; q < 16; ++q) { \
                const uchar256 u0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); \
                const uchar256 u1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); \
                cc0[1] += 1; \
                cc1[1] += 1; \
                MXFP4_DEQ_GENERIC_COL(u0); \
                MXFP4_DEQ_GENERIC_COL(u1); \
            } \
        } \
    }

#ifdef INDEXED
void main(tensor codes_lo, tensor codes_hi, tensor scales, tensor who, tensor out, int P_packed)
#else
void main(tensor codes_lo, tensor codes_hi, tensor scales, tensor out, int e_base, int P_packed)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int nblk = get_dim_size(scales, 1);
    const int tiles = get_dim_size(scales, 2);
    const int E = get_dim_size(scales, 3);
    const int e_lo = get_dim_size(codes_lo, 3);
    const unsigned u_packed = (unsigned)P_packed;
    const int P = (int)(u_packed & 0xFFFFu);
    const int q_sel = (int)((u_packed >> 16) & 0x3FFFu) - 1;
    const int fast_normal = (int)((u_packed >> 30) & 1u);
    const int mme_zero = (int)((u_packed >> 31) & 1u);
    if (P <= 0 || tiles % P != 0) return;
    if (q_sel >= P) return;
    const int tp = tiles / P;
    // A joined pair shares K rows. Its two slots occupy consecutive
    // column ranges in each row instead of separate matrix planes.
#ifdef INDEXED
    const int paired = get_dim_size(out, 0) == 512 * tp;
#else
    const int paired = 0;
#endif
    const int tt_base = q_sel >= 0 ? q_sel * tp : 0;
    const int ti_end = off[0] + sz[0];
    const int u_end = off[1] + sz[1];
    const int b_end = off[2] + sz[2] < nblk ? off[2] + sz[2] : nblk;

    if (fast_normal) {
        const bfloat128 lut_bf16 = mxfp4_build_e2m1_bf16_lut();
        if (mme_zero) {
            for (int u = off[1]; u < u_end; ++u) {
#ifdef INDEXED
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
#else
                const int e = e_base + u;
#endif
                if (e < 0 || e >= E) continue;
                if (e >= e_lo) {
                    const int ce = e - e_lo;
                    MXFP4_DEQ_FAST_BODY(codes_hi, 1)
                } else {
                    const int ce = e;
                    MXFP4_DEQ_FAST_BODY(codes_lo, 1)
                }
            }
        } else {
            for (int u = off[1]; u < u_end; ++u) {
#ifdef INDEXED
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
#else
                const int e = e_base + u;
#endif
                if (e < 0 || e >= E) continue;
                if (e >= e_lo) {
                    const int ce = e - e_lo;
                    MXFP4_DEQ_FAST_BODY(codes_hi, 0)
                } else {
                    const int ce = e;
                    MXFP4_DEQ_FAST_BODY(codes_lo, 0)
                }
            }
        }
    } else {
        for (int u = off[1]; u < u_end; ++u) {
#ifdef INDEXED
            const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
#else
            const int e = e_base + u;
#endif
            if (e < 0 || e >= E) continue;
            if (e >= e_lo) {
                const int ce = e - e_lo;
                MXFP4_DEQ_GENERIC_BODY(codes_hi)
            } else {
                const int ce = e;
                MXFP4_DEQ_GENERIC_BODY(codes_lo)
            }
        }
    }
}
