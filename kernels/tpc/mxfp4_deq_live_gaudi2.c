// mxfp4_deq_live_gaudi2.c: dead-channel-compacted MXFP4 unpack from variable-width tiled HBM
// pools into dense BLayout::Kn BF16 weight banks for MME / CompactTrain.
//
// Builds two objects:
//   -DLIVE_W1 -> mxfp4_deq_w1_live_gaudi2.o
//     in0  codes_lo u8   {256, K/2, tiles_lo}       compacted w1 codes, global tiles 0..tiles_lo
//     in1  codes_hi u8   {256, K/2, tiles_hi}       compacted w1 codes, global tiles tiles_lo..T
//     in2  scales   u8   {256, K/32, total_tiles}   compacted w1 UE8M0 scales
//     in3  who      i32  {U}                        expert id per output slot (<0 or >=E skipped)
//     in4  exp_meta i32  {4, E}                     [w1_tile_off, tiles_live, w2_pair_off, n_live]
//     out0 out      bf16 {N_live/P, K, U, P_out}    zero-fills tt >= tiles_live[e] with 0 HBM reads
//     scalar: P_packed (same bits as mxfp4_deq_sel: P, q_sel+1, bit 30 fast_normal, bit 31 mme_zero)
//     index space: {q_sel >= 0 ? tp : tp * P, U, K/32} where tp = N_live_piece / 256
//
//   -DLIVE_W2 -> mxfp4_deq_w2_live_gaudi2.o
//     in0  codes_lo u8   {256, total_pairs, nt_lo}  compacted w2 codes (contiguous pairs per tile)
//     in1  codes_hi u8   {256, total_pairs, nt_hi}  compacted w2 codes (tiles nt_lo..NT2)
//     in2  scales   u8   {256, nblk_orig, NT2, E}   original unmodified w2 UE8M0 scales
//     in3  who      i32  {U}                        expert id per output slot (<0 or >=E skipped)
//     in4  exp_meta i32  {4, E}                     [w1_tile_off, tiles_live, w2_pair_off, n_live]
//     in5  blk_off  i32  {nblk_orig + 1, E}         prefix live-channel count per original 32-col block
//     out0 out      bf16 {N/P, d_exp_live, U, P_out} zero-fills [n_live[e]..d_exp_live) across dim 2
//     scalar: P_packed (same bit layout as mxfp4_deq_sel)
//     index space: {q_sel >= 0 ? tp : NT2, U, nblk_orig} where tp = NT2 / P
#include "mxfp4_common.h"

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

#define MXFP4_DEQ_GENERIC_COL(u_) do { \
    const uchar256 idx_ = (u_) | (unsigned char)0x80; \
    v_bf16_st_tnsr(oc0, out, mxfp4_scaled(mxfp4_indices(idx_, false), su1)); \
    v_bf16_st_tnsr(oc1, out, mxfp4_scaled(mxfp4_indices(idx_, true), su2)); \
    oc0[1] += 1; \
    oc1[1] += 1; \
} while (0)

#ifdef LIVE_W1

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

#define MXFP4_LIVE_W1_FAST_BLOCKS(CODES_T, MME_ZERO) do { \
    int5 sc0 = {0, off[2], gt, 0, 0}; \
    int5 sc1 = {128, off[2], gt, 0, 0}; \
    int5 cc0 = {0, 16 * off[2], cg, 0, 0}; \
    int5 cc1 = {128, 16 * off[2], cg, 0, 0}; \
    for (int b = off[2]; b < b_end; ++b) { \
        const ushort128 sh1 = (v_u16_ld_tnsr_b(sc0, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
        const ushort128 sh2 = (v_u16_ld_tnsr_b(sc1, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
        sc0[1] += 1; \
        sc1[1] += 1; \
        const bfloat128 sf1 = *(const bfloat128*)&sh1; \
        const bfloat128 sf2 = *(const bfloat128*)&sh2; \
        uchar256 p0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        uchar256 p1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        uchar256 p2 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        uchar256 p3 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        uchar256 n0_v = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        uchar256 n1_v = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        uchar256 n2_v = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
        uchar256 n3_v = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
        bfloat128 s0, s1, s2, s3, s4, s5, s6, s7; \
        MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p2, s4, s5, MME_ZERO); \
        MXFP4_DEQ_COL_COMPUTE(p3, s6, s7, MME_ZERO); \
        p0 = n0_v; p1 = n1_v; p2 = n2_v; p3 = n3_v; \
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
    } \
} while (0)

#define MXFP4_LIVE_W1_GENERIC_BLOCKS(CODES_T) do { \
    int5 sc0 = {0, off[2], gt, 0, 0}; \
    int5 sc1 = {128, off[2], gt, 0, 0}; \
    int5 cc0 = {0, 16 * off[2], cg, 0, 0}; \
    int5 cc1 = {128, 16 * off[2], cg, 0, 0}; \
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
} while (0)

#define MXFP4_LIVE_W1_ZERO_TILE() do { \
    const bfloat128 z_ = (bfloat128)0; \
    const int n_cols_ = 32 * (b_end - off[2]); \
    for (int c_ = 0; c_ < n_cols_; c_ += 4) { \
        MXFP4_DEQ_STORE_4COLS(z_, z_, z_, z_, z_, z_, z_, z_); \
    } \
} while (0)

void main(
    tensor codes_lo,
    tensor codes_hi,
    tensor scales,
    tensor who,
    tensor exp_meta,
    tensor out,
    int P_packed)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int nblk = get_dim_size(scales, 1);
    const int tiles_lo = get_dim_size(codes_lo, 2);
    const int E = get_dim_size(exp_meta, 1);
    const int tp = get_dim_size(out, 0) / 256;
    const unsigned u_packed = (unsigned)P_packed;
    const int P = (int)(u_packed & 0xFFFFu);
    const int q_sel = (int)((u_packed >> 16) & 0x3FFFu) - 1;
    const int fast_normal = (int)((u_packed >> 30) & 1u);
    const int mme_zero = (int)((u_packed >> 31) & 1u);
    if (P <= 0 || tp <= 0 || q_sel >= P) return;
    const int tt_base = q_sel >= 0 ? q_sel * tp : 0;
    const int ti_end = off[0] + sz[0];
    const int u_end = off[1] + sz[1];
    const int b_end = off[2] + sz[2] < nblk ? off[2] + sz[2] : nblk;

    if (fast_normal) {
        const bfloat128 lut_bf16 = mxfp4_build_e2m1_bf16_lut();
        if (mme_zero) {
            for (int u = off[1]; u < u_end; ++u) {
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
                if (e < 0 || e >= E) continue;
                const int tile_off = s_i32_ld_g(gen_addr(((int5){0, e, 0, 0, 0}), exp_meta));
                const int tiles_live = s_i32_ld_g(gen_addr(((int5){1, e, 0, 0, 0}), exp_meta));
                for (int ti = off[0]; ti < ti_end; ++ti) {
                    const int tt = tt_base + ti;
                    const int piece = q_sel >= 0 ? 0 : (tt / tp);
                    const int n0 = 256 * (tt % tp);
                    int5 oc0 = {n0, 32 * off[2], u, piece, 0};
                    int5 oc1 = {n0 + 128, 32 * off[2], u, piece, 0};
                    if (tt >= tiles_live) {
                        MXFP4_LIVE_W1_ZERO_TILE();
                    } else {
                        const int gt = tile_off + tt;
                        if (gt >= tiles_lo) {
                            const int cg = gt - tiles_lo;
                            MXFP4_LIVE_W1_FAST_BLOCKS(codes_hi, 1);
                        } else {
                            const int cg = gt;
                            MXFP4_LIVE_W1_FAST_BLOCKS(codes_lo, 1);
                        }
                    }
                }
            }
        } else {
            for (int u = off[1]; u < u_end; ++u) {
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
                if (e < 0 || e >= E) continue;
                const int tile_off = s_i32_ld_g(gen_addr(((int5){0, e, 0, 0, 0}), exp_meta));
                const int tiles_live = s_i32_ld_g(gen_addr(((int5){1, e, 0, 0, 0}), exp_meta));
                for (int ti = off[0]; ti < ti_end; ++ti) {
                    const int tt = tt_base + ti;
                    const int piece = q_sel >= 0 ? 0 : (tt / tp);
                    const int n0 = 256 * (tt % tp);
                    int5 oc0 = {n0, 32 * off[2], u, piece, 0};
                    int5 oc1 = {n0 + 128, 32 * off[2], u, piece, 0};
                    if (tt >= tiles_live) {
                        MXFP4_LIVE_W1_ZERO_TILE();
                    } else {
                        const int gt = tile_off + tt;
                        if (gt >= tiles_lo) {
                            const int cg = gt - tiles_lo;
                            MXFP4_LIVE_W1_FAST_BLOCKS(codes_hi, 0);
                        } else {
                            const int cg = gt;
                            MXFP4_LIVE_W1_FAST_BLOCKS(codes_lo, 0);
                        }
                    }
                }
            }
        }
    } else {
        for (int u = off[1]; u < u_end; ++u) {
            const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
            if (e < 0 || e >= E) continue;
            const int tile_off = s_i32_ld_g(gen_addr(((int5){0, e, 0, 0, 0}), exp_meta));
            const int tiles_live = s_i32_ld_g(gen_addr(((int5){1, e, 0, 0, 0}), exp_meta));
            for (int ti = off[0]; ti < ti_end; ++ti) {
                const int tt = tt_base + ti;
                const int piece = q_sel >= 0 ? 0 : (tt / tp);
                const int n0 = 256 * (tt % tp);
                int5 oc0 = {n0, 32 * off[2], u, piece, 0};
                int5 oc1 = {n0 + 128, 32 * off[2], u, piece, 0};
                if (tt >= tiles_live) {
                    MXFP4_LIVE_W1_ZERO_TILE();
                } else {
                    const int gt = tile_off + tt;
                    if (gt >= tiles_lo) {
                        const int cg = gt - tiles_lo;
                        MXFP4_LIVE_W1_GENERIC_BLOCKS(codes_hi);
                    } else {
                        const int cg = gt;
                        MXFP4_LIVE_W1_GENERIC_BLOCKS(codes_lo);
                    }
                }
            }
        }
    }
}

#else  // LIVE_W2

#define MXFP4_LIVE_W2_STORE_2COLS(s0_, s1_, s2_, s3_) do { \
    v_bf16_st_tnsr(oc0, out, (s0_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s1_)); oc1[1] += 1; \
    v_bf16_st_tnsr(oc0, out, (s2_)); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, (s3_)); oc1[1] += 1; \
} while (0)

#define MXFP4_LIVE_W2_FAST_1COL(u_, MME_ZERO) do { \
    bfloat128 d0_, d1_; \
    MXFP4_DEQ_COL_COMPUTE(u_, d0_, d1_, MME_ZERO); \
    v_bf16_st_tnsr(oc0, out, d0_); oc0[1] += 1; \
    v_bf16_st_tnsr(oc1, out, d1_); oc1[1] += 1; \
} while (0)

#define MXFP4_LIVE_W2_FAST_BLOCKS(CODES_T, MME_ZERO) do { \
    int c0 = s_i32_ld_g(gen_addr(((int5){b_start, e, 0, 0, 0}), blk_off)); \
    int5 oc0 = {n0, c0, u, piece, 0}; \
    int5 oc1 = {n0 + 128, c0, u, piece, 0}; \
    for (int b = b_start; b < b_end; ++b) { \
        const int c1 = s_i32_ld_g(gen_addr(((int5){b + 1, e, 0, 0, 0}), blk_off)); \
        if (c1 > c0) { \
            const int5 sc0 = {0, b, tt, e, 0}; \
            const int5 sc1 = {128, b, tt, e, 0}; \
            const ushort128 sh1 = (v_u16_ld_tnsr_b(sc0, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
            const ushort128 sh2 = (v_u16_ld_tnsr_b(sc1, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF) << 7; \
            const bfloat128 sf1 = *(const bfloat128*)&sh1; \
            const bfloat128 sf2 = *(const bfloat128*)&sh2; \
            int c = c0; \
            if (c & 1) { \
                const int5 c_hi = {128, pair_off + (c >> 1), ctt, 0, 0}; \
                const uchar256 u_hi = v_u8_ld_tnsr_b(c_hi, CODES_T, MXFP4_CODE_LD_SW); \
                MXFP4_LIVE_W2_FAST_1COL(u_hi, MME_ZERO); \
                c += 1; \
            } \
            const int n_pairs = (c1 - c) >> 1; \
            if (n_pairs >= 2) { \
                int5 cc0 = {0, pair_off + (c >> 1), ctt, 0, 0}; \
                int5 cc1 = {128, pair_off + (c >> 1), ctt, 0, 0}; \
                uchar256 p0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
                uchar256 p1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
                uchar256 q0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
                uchar256 q1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
                bfloat128 s0, s1, s2, s3; \
                MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
                MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
                p0 = q0; p1 = q1; \
                for (int g = 2; g < n_pairs; ++g) { \
                    const uchar256 n0_v = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
                    const uchar256 n1_v = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
                    MXFP4_LIVE_W2_STORE_2COLS(s0, s1, s2, s3); \
                    bfloat128 t0, t1, t2, t3; \
                    MXFP4_DEQ_COL_COMPUTE(p0, t0, t1, MME_ZERO); \
                    MXFP4_DEQ_COL_COMPUTE(p1, t2, t3, MME_ZERO); \
                    s0 = t0; s1 = t1; s2 = t2; s3 = t3; \
                    p0 = n0_v; p1 = n1_v; \
                } \
                MXFP4_LIVE_W2_STORE_2COLS(s0, s1, s2, s3); \
                MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
                MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
                MXFP4_LIVE_W2_STORE_2COLS(s0, s1, s2, s3); \
                c += 2 * n_pairs; \
            } else if (n_pairs == 1) { \
                const int5 cc0 = {0, pair_off + (c >> 1), ctt, 0, 0}; \
                const int5 cc1 = {128, pair_off + (c >> 1), ctt, 0, 0}; \
                const uchar256 p0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); \
                const uchar256 p1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); \
                bfloat128 s0, s1, s2, s3; \
                MXFP4_DEQ_COL_COMPUTE(p0, s0, s1, MME_ZERO); \
                MXFP4_DEQ_COL_COMPUTE(p1, s2, s3, MME_ZERO); \
                MXFP4_LIVE_W2_STORE_2COLS(s0, s1, s2, s3); \
                c += 2; \
            } \
            if (c < c1) { \
                const int5 c_lo = {0, pair_off + (c >> 1), ctt, 0, 0}; \
                const uchar256 u_lo = v_u8_ld_tnsr_b(c_lo, CODES_T, MXFP4_CODE_LD_SW); \
                MXFP4_LIVE_W2_FAST_1COL(u_lo, MME_ZERO); \
            } \
        } \
        c0 = c1; \
    } \
} while (0)

#define MXFP4_LIVE_W2_GENERIC_BLOCKS(CODES_T) do { \
    int c0 = s_i32_ld_g(gen_addr(((int5){b_start, e, 0, 0, 0}), blk_off)); \
    int5 oc0 = {n0, c0, u, piece, 0}; \
    int5 oc1 = {n0 + 128, c0, u, piece, 0}; \
    for (int b = b_start; b < b_end; ++b) { \
        const int c1 = s_i32_ld_g(gen_addr(((int5){b + 1, e, 0, 0, 0}), blk_off)); \
        if (c1 > c0) { \
            const int5 sc0 = {0, b, tt, e, 0}; \
            const int5 sc1 = {128, b, tt, e, 0}; \
            const ushort128 su1 = v_u16_ld_tnsr_b(sc0, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF; \
            const ushort128 su2 = v_u16_ld_tnsr_b(sc1, scales, MXFP4_SCALE_LD_SW) & (unsigned short)0x00FF; \
            int c = c0; \
            if (c & 1) { \
                const int5 c_hi = {128, pair_off + (c >> 1), ctt, 0, 0}; \
                const uchar256 u_hi = v_u8_ld_tnsr_b(c_hi, CODES_T, MXFP4_CODE_LD_SW); \
                MXFP4_DEQ_GENERIC_COL(u_hi); \
                c += 1; \
            } \
            const int n_pairs = (c1 - c) >> 1; \
            int5 cc0 = {0, pair_off + (c >> 1), ctt, 0, 0}; \
            int5 cc1 = {128, pair_off + (c >> 1), ctt, 0, 0}; \
            for (int g = 0; g < n_pairs; ++g) { \
                const uchar256 u0 = v_u8_ld_tnsr_b(cc0, CODES_T, MXFP4_CODE_LD_SW); cc0[1] += 1; \
                const uchar256 u1 = v_u8_ld_tnsr_b(cc1, CODES_T, MXFP4_CODE_LD_SW); cc1[1] += 1; \
                MXFP4_DEQ_GENERIC_COL(u0); \
                MXFP4_DEQ_GENERIC_COL(u1); \
            } \
            c += 2 * n_pairs; \
            if (c < c1) { \
                const int5 c_lo = {0, pair_off + (c >> 1), ctt, 0, 0}; \
                const uchar256 u_lo = v_u8_ld_tnsr_b(c_lo, CODES_T, MXFP4_CODE_LD_SW); \
                MXFP4_DEQ_GENERIC_COL(u_lo); \
            } \
        } \
        c0 = c1; \
    } \
} while (0)

#define MXFP4_LIVE_W2_ZERO_TAIL() do { \
    if (t1 > t0) { \
        const bfloat128 z_ = (bfloat128)0; \
        int5 zc0 = {n0, n_live + t0, u, piece, 0}; \
        int5 zc1 = {n0 + 128, n_live + t0, u, piece, 0}; \
        for (int tc = t0; tc < t1; ++tc) { \
            v_bf16_st_tnsr(zc0, out, z_); zc0[1] += 1; \
            v_bf16_st_tnsr(zc1, out, z_); zc1[1] += 1; \
        } \
    } \
} while (0)

void main(
    tensor codes_lo,
    tensor codes_hi,
    tensor scales,
    tensor who,
    tensor exp_meta,
    tensor blk_off,
    tensor out,
    int P_packed)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int nblk = get_dim_size(scales, 1);
    const int tiles = get_dim_size(scales, 2);
    const int E = get_dim_size(scales, 3);
    const int nt_lo = get_dim_size(codes_lo, 2);
    const int d_exp_live = get_dim_size(out, 1);
    const unsigned u_packed = (unsigned)P_packed;
    const int P = (int)(u_packed & 0xFFFFu);
    const int q_sel = (int)((u_packed >> 16) & 0x3FFFu) - 1;
    const int fast_normal = (int)((u_packed >> 30) & 1u);
    const int mme_zero = (int)((u_packed >> 31) & 1u);
    if (P <= 0 || tiles % P != 0 || q_sel >= P) return;
    const int tp = tiles / P;
    const int tt_base = q_sel >= 0 ? q_sel * tp : 0;
    const int ti_end = off[0] + sz[0];
    const int u_end = off[1] + sz[1];
    const int b_start = off[2];
    const int b_end = off[2] + sz[2] < nblk ? off[2] + sz[2] : nblk;

    if (fast_normal) {
        const bfloat128 lut_bf16 = mxfp4_build_e2m1_bf16_lut();
        if (mme_zero) {
            for (int u = off[1]; u < u_end; ++u) {
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
                if (e < 0 || e >= E) continue;
                const int pair_off = s_i32_ld_g(gen_addr(((int5){2, e, 0, 0, 0}), exp_meta));
                const int n_live = s_i32_ld_g(gen_addr(((int5){3, e, 0, 0, 0}), exp_meta));
                const int tail = d_exp_live - n_live;
                const int t0 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_start) / (unsigned)nblk) : 0;
                const int t1 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_end) / (unsigned)nblk) : 0;
                for (int ti = off[0]; ti < ti_end; ++ti) {
                    const int tt = tt_base + ti;
                    const int piece = q_sel >= 0 ? 0 : (tt / tp);
                    const int n0 = 256 * (tt % tp);
                    if (tt >= nt_lo) {
                        const int ctt = tt - nt_lo;
                        MXFP4_LIVE_W2_FAST_BLOCKS(codes_hi, 1);
                    } else {
                        const int ctt = tt;
                        MXFP4_LIVE_W2_FAST_BLOCKS(codes_lo, 1);
                    }
                    MXFP4_LIVE_W2_ZERO_TAIL();
                }
            }
        } else {
            for (int u = off[1]; u < u_end; ++u) {
                const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
                if (e < 0 || e >= E) continue;
                const int pair_off = s_i32_ld_g(gen_addr(((int5){2, e, 0, 0, 0}), exp_meta));
                const int n_live = s_i32_ld_g(gen_addr(((int5){3, e, 0, 0, 0}), exp_meta));
                const int tail = d_exp_live - n_live;
                const int t0 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_start) / (unsigned)nblk) : 0;
                const int t1 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_end) / (unsigned)nblk) : 0;
                for (int ti = off[0]; ti < ti_end; ++ti) {
                    const int tt = tt_base + ti;
                    const int piece = q_sel >= 0 ? 0 : (tt / tp);
                    const int n0 = 256 * (tt % tp);
                    if (tt >= nt_lo) {
                        const int ctt = tt - nt_lo;
                        MXFP4_LIVE_W2_FAST_BLOCKS(codes_hi, 0);
                    } else {
                        const int ctt = tt;
                        MXFP4_LIVE_W2_FAST_BLOCKS(codes_lo, 0);
                    }
                    MXFP4_LIVE_W2_ZERO_TAIL();
                }
            }
        }
    } else {
        for (int u = off[1]; u < u_end; ++u) {
            const int e = s_i32_ld_g(gen_addr(((int5){u, 0, 0, 0, 0}), who));
            if (e < 0 || e >= E) continue;
            const int pair_off = s_i32_ld_g(gen_addr(((int5){2, e, 0, 0, 0}), exp_meta));
            const int n_live = s_i32_ld_g(gen_addr(((int5){3, e, 0, 0, 0}), exp_meta));
            const int tail = d_exp_live - n_live;
            const int t0 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_start) / (unsigned)nblk) : 0;
            const int t1 = tail > 0 ? (int)(((unsigned)tail * (unsigned)b_end) / (unsigned)nblk) : 0;
            for (int ti = off[0]; ti < ti_end; ++ti) {
                const int tt = tt_base + ti;
                const int piece = q_sel >= 0 ? 0 : (tt / tp);
                const int n0 = 256 * (tt % tp);
                if (tt >= nt_lo) {
                    const int ctt = tt - nt_lo;
                    MXFP4_LIVE_W2_GENERIC_BLOCKS(codes_hi);
                } else {
                    const int ctt = tt;
                    MXFP4_LIVE_W2_GENERIC_BLOCKS(codes_lo);
                }
                MXFP4_LIVE_W2_ZERO_TAIL();
            }
        }
    }
}

#endif
