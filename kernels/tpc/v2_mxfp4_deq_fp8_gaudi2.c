// v2_mxfp4_deq_fp8_gaudi2.c: 3-VPU-op MXFP4 -> Gaudi 2 FP8-143 (bias 7) unpack directly into
// SRAM/HBM BLayout::Kn buffers for MME FP8-143 GEMM, driven by compact 4-word per-slot metadata.
//
// Each output row n factors out a power-of-two scale R[n] = 2^(e_base[n] - 127) at load time
// where e_base[n] = max_b(s[n, b]) - 5. The 16-entry E2M1 LUT places non-zero magnitudes 0.5..6.0
// at FP8-143 exponents 11..14 (0x58..0x74 positive, 0xD8..0xF4 negative, strictly below Gaudi 2's
// exp-15 Inf/NaN 0x78..0x7F), with BOTH +0.0 (code 0) and -0.0 (code 8) mapped to 0x00.
// The stored scale byte is the non-negative exponent distance:
//   dist_shift[n, b] = (uint8_t)((e_base[n] + 5 - s[n, b]) << 3)  in [0..80] (0xFF for w2 overflow
//   blocks carried at full FP32 precision in Comb2Row -> 0 weights changed across all 36 layers).
//
// Inner loop per 4 columns (1,024 weights):
//   4 LD_TNSR(UNPCK_4_TO_8) (512 B codes = 2 L0 lines)
//   4x (or 0x80 + shuffle.u8 + sub.u8 SW_SAT) = 12 VPU ops (3.0 ops/col!)
//   4 ST_TNSR (1,024 B FP8-143)
// Unroll the 16 pairs of each full scale block. Sparse W2 pipelines groups of four.
//
// Compact slot_meta i32 {4, N_slots} layout (written once per slot by v2_route_plan / v2_plan_place):
//   word 0: e                                       (expert ID in 0..E-1, or -1 if empty slot)
//   word 1: w1_tile_base                            (starting tile in w1_codes/w1_dshifts/w1_r1)
//   word 2: (l_live4 << 16) | (tiles_w1 << 1) | uhi (4-aligned living cols, w1 tile count, w2 half)
//   word 3: (p_base_w2 << 7) | used                 (w2 pair offset in half, active rows in 0..=64)
//
// Builds:
//   default (v2_mxfp4_deq_fp8_gaudi2.o):
//     Dense-living w1 unpack via compact slot_meta (zero per-tile job tables, zero division).
//     in0  codes_lo  u8  {256, d_lat/2, tiles_lo}
//     in1  codes_hi  u8  {256, d_lat/2, tiles_hi}
//     in2  dshifts   u8  {256, d_lat/32, total_tiles}
//     in3  slot_meta i32 {4, N_slots}
//     out0 out       f8  {256, bank_lines}
//     Scalars: w0_slot (starting slot of wave), tiles_w1_max (d_exp_live / 256)
//     Index space: 3D {lt: tiles_w1_max, u: W, b: d_lat/32}
//
//   -DW2_LIVE (v2_mxfp4_deq_fp8_w2_gaudi2.o):
//     4-aligned living-column w2 unpack with SLM-cached cnt4 metadata, continuous
//     cross-block 3-stage pipeline, and 24-core parallel tail zero-fill (zero global scalar loads in
//     block loop, zero integer division).
//     in0  codes_lo  u8  {256, pairs_lo, tiles2}  (+4 tail pairs allocated for safe prefetch)
//     in1  codes_hi  u8  {256, pairs_hi, tiles2}  (+4 tail pairs allocated for safe prefetch)
//     in2  dshifts   u8  {256, nblk_orig, tiles2, E}
//     in3  blk_meta  i32 {nblk_orig/4 + n_chunks, E}  packed 4x u8 cnt4[b] followed by ch_c0[ch]
//     in4  slot_meta i32 {4, N_slots}
//     out0 out       f8  {256, bank_lines}
//     Scalars: w0_slot (starting slot of wave), pack_kn = k_pad | (n_chunks_shift << 16)
//     Index space: 3D {tq: tiles2, u: W, ch: n_chunks}
#include "ik_common.h"

#define V2_CODE_LD_SW (SW_UNPACK | SW_UNPCK_4_TO_8)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline uchar256 v2_undef_u8(void) { uchar256 u; return u; }
#pragma clang diagnostic pop

// 16-entry FP8-143 (bias 7) E2M1 LUT replicated 16x across 256 lanes, placed at exponents 11..14
// (0x58..0x74 pos, 0xD8..0xF4 neg, strictly below Gaudi 2's exp-15 Inf/NaN), with both +/-0 -> 0x00.
static inline uchar256 v2_build_e2m1_fp8_lut(void)
{
    const uchar256 lid = read_lane_id_1b_b();
    const uchar256 c = lid & (unsigned char)15;
    const uchar256 sign = (c & (unsigned char)8) << 4;
    const uchar256 mag = c & (unsigned char)7;
    const uchar256 big = (mag << 2) + (unsigned char)0x58;
    const uchar256 nz = v_u8_sel_eq_u8_b(mag, (unsigned char)1, (uchar256)0x58, big);
    const uchar256 signed_nz = sign | nz;
    return v_u8_sel_eq_u8_b(mag, (unsigned char)0, (uchar256)0, signed_nz);
}

// 3 VPU ops per 256 FP8-143 weights: OR 0x80 + shuffle.u8 + saturating u8 subtract.
// 0x00 - dist_shift saturates to 0x00 (+/-0 preserved); negative values >= 0xD8 keep sign bit 7
// since 0xD8 - 0x50 = 0x88 > 0x80; w2 overflow blocks use dist_shift = 0xFF (zeroed here, exact in Comb2Row).
#define V2_FP8_DEQ_COL(u_, out_v_) do { \
    const uchar256 uu_ = v2_undef_u8(); \
    const uchar256 idx_ = (u_) | (unsigned char)0x80; \
    const uchar256 q_ = v_u8_shuffle_b(lut_fp8, idx_, 0, uu_); \
    (out_v_) = v_u8_sub_b(q_, dist_shift, SW_SAT); \
} while (0)

#define V2_FP8_ST_COL(v_) do { \
    v_f8_st_tnsr(oc, out, *(const minifloat256*)&(v_)); \
    oc[1] += dst_stride; \
} while (0)

#define V2_UNPACK_PAIRS(CODES_T) { \
    _Pragma("unroll(16)") \
    for (int pair = 0; pair < 16; ++pair) { \
        uchar256 lo = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
        V2_FP8_DEQ_COL(lo, lo); V2_FP8_ST_COL(lo); \
        uchar256 hi = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
        V2_FP8_DEQ_COL(hi, hi); V2_FP8_ST_COL(hi); \
    } \
}

#define V2_SCALE_BLOCK(CODES_T) { \
    const uchar256 dist_shift = v_u8_ld_tnsr_b(sc, dshifts); sc[1] += 1; \
    V2_UNPACK_PAIRS(CODES_T) \
}

#if !defined(W2_LIVE)

#define V2_W1_TILES(CODES_T, BEGIN, END, OFFSET, COUNT) { \
    _Pragma("unroll(1)") \
    for (int lt = (BEGIN); lt < (END); ++lt) { \
        const int src_tile = tbase + lt; \
        const int ct = src_tile - (OFFSET); \
        int5 sc = {0, off[2], src_tile, 0, 0}; \
        int5 cc0 = {0, 16 * off[2], ct, 0, 0}; \
        int5 cc1 = {128, 16 * off[2], ct, 0, 0}; \
        int5 oc = {0, w1_b_base + lt + 32 * off[2] * dst_stride, 0, 0, 0}; \
        for (int b = 0; b < (COUNT); ++b) V2_SCALE_BLOCK(CODES_T) \
    } \
}

// The balanced grid typically gives a worker one or two scale blocks per tile.
// Keep those trips straight-line and keep a bounded loop for wider boxes.
#define V2_W1_RUN(COUNT) { \
    V2_W1_TILES(codes_lo, off[0], lo_end, 0, COUNT) \
    V2_W1_TILES(codes_hi, hi_start, last, tiles_lo, COUNT) \
}

void main(
    tensor codes_lo,
    tensor codes_hi,
    tensor dshifts,
    tensor slot_meta,
    tensor out,
    int w0_slot,
    int tiles_w1_max)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int d_lat = get_dim_size(codes_lo, 1) << 1;
    const int tiles_lo = get_dim_size(codes_lo, 2);
    const int nblk = get_dim_size(dshifts, 1);
    const int total_tiles = get_dim_size(dshifts, 2);
    const int n_slots = get_dim_size(slot_meta, 1);
    if (tiles_w1_max <= 0) return;

    const int lt_end = off[0] + sz[0] < tiles_w1_max ? off[0] + sz[0] : tiles_w1_max;
    const int u_end = off[1] + sz[1];
    const int b_end = off[2] + sz[2] < nblk ? off[2] + sz[2] : nblk;
    const uchar256 lut_fp8 = v2_build_e2m1_fp8_lut();
    const int dst_stride = tiles_w1_max;

    for (int u = off[1]; u < u_end; ++u) {
        const int s = w0_slot + u;
        if (s < 0 || s >= n_slots) continue;
        const int e = s_i32_ld_g(gen_addr(((int5){0, s, 0, 0, 0}), slot_meta));
        if (e < 0) continue;
        const int tbase = s_i32_ld_g(gen_addr(((int5){1, s, 0, 0, 0}), slot_meta));
        const unsigned m2 = (unsigned)s_i32_ld_g(gen_addr(((int5){2, s, 0, 0, 0}), slot_meta));
        const int tw1 = (int)((m2 >> 1) & 0x7FFFu);
        const int w1_b_base = u * (d_lat * tiles_w1_max);

        // TODO(rusty-bends-overhaul): split the live worker range at tiles_lo without gaps or overlap.
        if (tw1 <= off[0] || (unsigned)tbase >= (unsigned)total_tiles) continue;
        const int live_end = tw1 < lt_end ? tw1 : lt_end;
        const int last = live_end < total_tiles - tbase ? live_end : total_tiles - tbase;
        const int split = tiles_lo - tbase;
        const int lo_end = last < split ? last : split;
        const int hi_start = off[0] > split ? off[0] : split;
        const int blocks = b_end - off[2];
        if (blocks <= 0) continue;
        if (blocks == 1) V2_W1_RUN(1)
        else if (blocks == 2) V2_W1_RUN(2)
        else V2_W1_RUN(blocks)
    }
}

#else // W2_LIVE

#define MAX_CH_WORDS 32 // up to 128 blocks per chunk (512 B SLM)
__local__ unsigned CNT_SLM[4 * MAX_CH_WORDS];

// Continuous cross-block 3-stage pipeline over all 4-aligned living blocks in a chunk.
// Zero branches inside the 4-col group loop, zero odd/tail stalls, zero global scalar loads!
#define V2_W2_CONT_PIPE(CODES_T) { \
    int5 cc0 = {0, (c_base + c0_ch) >> 1, tile_q, 0, 0}; \
    int5 cc1 = {128, (c_base + c0_ch) >> 1, tile_q, 0, 0}; \
    int5 oc = {0, dst_base + c0_ch * dst_stride, 0, 0, 0}; \
    uchar256 p0 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
    uchar256 p1 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
    uchar256 p2 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
    uchar256 p3 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
    uchar256 n0 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
    uchar256 n1 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
    uchar256 n2 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
    uchar256 n3 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
    uchar256 dist_shift = v_u8_ld_tnsr_b(((int5){0, b0 + bi_first, tile_q, e, 0}), dshifts); \
    uchar256 s0, s1, s2, s3; \
    V2_FP8_DEQ_COL(p0, s0); \
    V2_FP8_DEQ_COL(p1, s1); \
    V2_FP8_DEQ_COL(p2, s2); \
    V2_FP8_DEQ_COL(p3, s3); \
    p0 = n0; p1 = n1; p2 = n2; p3 = n3; \
    for (int g = 1; g < first_cnt4; ++g) { \
        const uchar256 q0 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
        const uchar256 q1 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
        const uchar256 q2 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
        const uchar256 q3 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
        V2_FP8_ST_COL(s0); \
        V2_FP8_ST_COL(s1); \
        V2_FP8_ST_COL(s2); \
        V2_FP8_ST_COL(s3); \
        uchar256 t0, t1, t2, t3; \
        V2_FP8_DEQ_COL(p0, t0); \
        V2_FP8_DEQ_COL(p1, t1); \
        V2_FP8_DEQ_COL(p2, t2); \
        V2_FP8_DEQ_COL(p3, t3); \
        s0 = t0; s1 = t1; s2 = t2; s3 = t3; \
        p0 = q0; p1 = q1; p2 = q2; p3 = q3; \
    } \
    _Pragma("unroll(4)") \
    for (int bi = bi_first + 1; bi < b_per_ch; ++bi) { \
        const int c4 = (int)CNT_SLM[bi]; \
        if (c4 <= 0) continue; \
        dist_shift = v_u8_ld_tnsr_b(((int5){0, b0 + bi, tile_q, e, 0}), dshifts); \
        for (int g = 0; g < c4; ++g) { \
            const uchar256 q0 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
            const uchar256 q1 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
            const uchar256 q2 = v_u8_ld_tnsr_b(cc0, CODES_T, V2_CODE_LD_SW); cc0[1] += 1; \
            const uchar256 q3 = v_u8_ld_tnsr_b(cc1, CODES_T, V2_CODE_LD_SW); cc1[1] += 1; \
            V2_FP8_ST_COL(s0); \
            V2_FP8_ST_COL(s1); \
            V2_FP8_ST_COL(s2); \
            V2_FP8_ST_COL(s3); \
            uchar256 t0, t1, t2, t3; \
            V2_FP8_DEQ_COL(p0, t0); \
            V2_FP8_DEQ_COL(p1, t1); \
            V2_FP8_DEQ_COL(p2, t2); \
            V2_FP8_DEQ_COL(p3, t3); \
            s0 = t0; s1 = t1; s2 = t2; s3 = t3; \
            p0 = q0; p1 = q1; p2 = q2; p3 = q3; \
        } \
    } \
    V2_FP8_ST_COL(s0); \
    V2_FP8_ST_COL(s1); \
    V2_FP8_ST_COL(s2); \
    V2_FP8_ST_COL(s3); \
}

void main(
    tensor codes_lo,
    tensor codes_hi,
    tensor dshifts,
    tensor blk_meta,
    tensor slot_meta,
    tensor out,
    int w0_slot,
    int pack_kn)
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
    const int nblk = get_dim_size(dshifts, 1);
    const int tiles2 = get_dim_size(dshifts, 2);
    const int n_slots = get_dim_size(slot_meta, 1);
    const unsigned u_kn = (unsigned)pack_kn;
    const int k_pad = (int)(u_kn & 0xFFFFu);
    const int ch_shift = (int)(u_kn >> 16);
    if (ch_shift < 0 || ch_shift > 3 || k_pad <= 0) return;
    const int n_chunks = 1 << ch_shift;
    const int n_words = nblk >> 2;
    const int words_per_ch = n_words >> ch_shift;
    if (words_per_ch <= 0 || words_per_ch > MAX_CH_WORDS) return;
    const int b_per_ch = words_per_ch << 2;

    const int tq_end = off[0] + sz[0] < tiles2 ? off[0] + sz[0] : tiles2;
    const int u_end = off[1] + sz[1];
    const int ch_end = off[2] + sz[2] < n_chunks ? off[2] + sz[2] : n_chunks;
    const uchar256 lut_fp8 = v2_build_e2m1_fp8_lut();
    const uchar256 z0 = (uchar256)0;
    const minifloat256 zf8 = *(const minifloat256*)&z0;
    const int dst_stride = tiles2;

    for (int u = off[1]; u < u_end; ++u) {
        const int s = w0_slot + u;
        if (s < 0 || s >= n_slots) continue;
        const int e = s_i32_ld_g(gen_addr(((int5){0, s, 0, 0, 0}), slot_meta));
        if (e < 0) continue;
        const unsigned m2 = (unsigned)s_i32_ld_g(gen_addr(((int5){2, s, 0, 0, 0}), slot_meta));
        const unsigned m3 = (unsigned)s_i32_ld_g(gen_addr(((int5){3, s, 0, 0, 0}), slot_meta));
        const int use_hi = (int)(m2 & 1u);
        const int l_live4 = (int)(m2 >> 16);
        const int c_base = (int)((m3 >> 7) << 1); // == 2 * p_base_w2 (always even)
        const int w2_b_base = u * (k_pad * tiles2);

        for (int ch = off[2]; ch < ch_end; ++ch) {
            const int w0 = ch * words_per_ch;
            const int b0 = ch * b_per_ch;
            // TODO(rusty-bends-overhaul): each count is at most 32, so a full sum implies all blocks are full.
            if (l_live4 == k_pad && l_live4 == nblk * 32) {
                for (int tile_q = off[0]; tile_q < tq_end; ++tile_q) {
                    int5 cc0 = {0, (c_base >> 1) + 16 * b0, tile_q, 0, 0};
                    int5 cc1 = {128, (c_base >> 1) + 16 * b0, tile_q, 0, 0};
                    int5 oc = {0, w2_b_base + tile_q + 32 * b0 * dst_stride, 0, 0, 0};
                    int5 sc = {0, b0, tile_q, e, 0};
                    if (use_hi) {
                        #pragma unroll(4)
                        for (int bi = 0; bi < b_per_ch; ++bi) V2_SCALE_BLOCK(codes_hi)
                    } else {
                        #pragma unroll(4)
                        for (int bi = 0; bi < b_per_ch; ++bi) V2_SCALE_BLOCK(codes_lo)
                    }
                }
                continue;
            }
            const int c0_ch = s_i32_ld_g(gen_addr(((int5){n_words + ch, e, 0, 0, 0}), blk_meta));
            // Decode each count once for reuse across all output tiles in this worker.
            // TODO(rusty-bends-overhaul): four counts per word fit 4 * MAX_CH_WORDS entries.
            #pragma unroll(4)
            for (int wi = 0; wi < words_per_ch; ++wi) {
                const unsigned counts = (unsigned)s_i32_ld_g(gen_addr(((int5){w0 + wi, e, 0, 0, 0}), blk_meta));
                CNT_SLM[4 * wi] = counts & 255u;
                CNT_SLM[4 * wi + 1] = (counts >> 8) & 255u;
                CNT_SLM[4 * wi + 2] = (counts >> 16) & 255u;
                CNT_SLM[4 * wi + 3] = counts >> 24;
            }
            int bi_first = -1;
            int first_cnt4 = 0;
            for (int bi = 0; bi < b_per_ch; ++bi) {
                const int c4 = (int)CNT_SLM[bi];
                if (c4 > 0) {
                    bi_first = bi;
                    first_cnt4 = c4;
                    break;
                }
            }

            // Split l_live4..k_pad tail zero-fill evenly across ALL n_chunks chunks (24 cores!)
            int pk0 = k_pad;
            int pk1 = k_pad;
            if (l_live4 < k_pad) {
                const int pad_n = k_pad - l_live4;
                const int p_per_ch = (pad_n + n_chunks - 1) >> ch_shift;
                pk0 = l_live4 + ch * p_per_ch;
                pk1 = pk0 + p_per_ch < k_pad ? pk0 + p_per_ch : k_pad;
            }

            for (int tile_q = off[0]; tile_q < tq_end; ++tile_q) {
                const int dst_base = w2_b_base + tile_q;
                if (bi_first >= 0) {
                    if (use_hi) {
                        V2_W2_CONT_PIPE(codes_hi)
                    } else {
                        V2_W2_CONT_PIPE(codes_lo)
                    }
                }
                if (pk0 < pk1) {
                    int5 oc = {0, dst_base + pk0 * dst_stride, 0, 0, 0};
                    #pragma unroll(16)
                    for (int k = pk0; k < pk1; ++k) {
                        v_f8_st_tnsr(oc, out, zf8); oc[1] += dst_stride;
                    }
                }
            }
        }
    }
}

#endif
