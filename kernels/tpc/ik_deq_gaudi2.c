// gaudium_ik_deq_{w4,w8}_{gu,dn}: expand one layer's packed routed experts (the code and scale pools gaudium_ik_w{4,8}_{gu,dn}
// read) into dense BF16 matrices for a prefill tile's matrix-engine form: every expert of the layer, every row of the tile.
// Builds: -DGU (gate-up pool -> wg, wu), default (down pool -> w2), -DW8 (block-32 int8 codes; default block-16 NVFP4 nibbles).
//
// A code vector of (expert e, tile tt, input column col) holds 256 output lanes. The lanes reach the f32 domain exactly as in the
// routed kernels (an int8 MAC into the int256 accumulator, here against ones, then the four i32 -> f32 conversions times the
// four f16 scale vectors), so lane i of quarter j = i % 4 sits at position l = i / 4 of float64 j. A pair (j = 0, 1) or (2, 3)
// packs into one bfloat128 with j even on the even lanes, so a store holds 128 consecutive positions p = 2 l + (j % 2):
//   gate-up: j / 2 picks gate (wg) or up (wu); channel 128 tt + 64 (j % 2) + l of expert e lands at column e EF + 128 tt + p.
//            Within each block of 128 channels the columns are in the order p (the "pair order"); wg and wu share it.
//   down:    output row 256 tt + 128 (j / 2) + p, in natural order; the input column (a channel of the expert) lands at row
//            e EF + pair-order position of the channel, so the down product reads the activations in the gate-up's column order.
//  in0 codes (W4: u8 {256, IN/2, TILES, NE}, W8: i8 {256, IN, TILES, NE})   in1 scales f16 {256, IN/BLK, TILES, NE}
//  in2 lut i8 {256} (W4 only)
//  gate-up out0 wg, out1 wu bf16 {NE EF, IN}        down out0 w2 bf16 {OUT, NE EF}
//  index space {IN / BLK, TILES, NE}.   scalar: EF
// -DBLOCKS (gate-up, Direct): wg and wu stored expert-block-major, bf16 {EB EF, IN, NE / EB}: block b holds experts b EB ..
// b EB + EB - 1 as its own dense [IN, EB EF] matrix, so a product reads one block of columns as one dense view.
// scalar: EB, after EF
// -DBANK (Direct): one matrix per expert as the routed products read it, K rows of N, in P equal pieces of its N columns:
//   gate-up: out0 w bf16 {2 EF / P, IN, NE, P}: piece q holds gate channels q EF / P .. and then the same up channels
//   down:    out0 w bf16 {OUT / P, EF, NE, P}:  piece q holds output channels q OUT / P ..; row = the channel's pair-order position
// scalar: P (it divides TILES), in the place of EF
// -DBANK -DFP8: the same matrices as FP8 codes with one power of two per output column of an expert, the least that brings the
//   column's largest value to at most 240:
//   out0 w fp8 {N, K, NE, P}, out1 ws bf16 {N, NE, P}: value = w * ws, N in blocks of 256 of one code tile each
//   gate-up: a block holds 128 gate channels and then the same 128 up channels (tiles in channel order); down: 256 output channels
//   index space {1, TILES, NE}: a point reads its tile twice, for the columns' largest values and to convert it
#ifdef W8
#define BLK 32
#else
#define BLK 16
#endif

#ifdef W8
#define LUT_PAR
#else
#define LUT_PAR tensor lut,
#endif
#ifdef FP8
#define OUT_PAR tensor w, tensor ws
#elif defined(BANK)
#define OUT_PAR tensor w
#elif defined(GU)
#define OUT_PAR tensor wg, tensor wu
#else
#define OUT_PAR tensor w2
#endif

#ifdef FP8
// The least power of two not below x / 240, and 1 where the column is zero.
static inline float64 step_of(const float64 x)
{
    const float64 s = x * (1.0f / 240.0f);
    const int64 e = v_i32_and_b(*(const int64*)&s, 0x7f800000);
    const float64 down = *(const float64*)&e;
    const float64 up = v_f32_sel_grt_f32_b(s, down, down * 2.0f, down);
    return v_f32_sel_grt_f32_b(x, 7.88860905e-31f, up, 1.0f);
}
// The reciprocal of a power of two.
static inline float64 over(const float64 p)
{
    const int64 r = (int64)0x7f000000 - *(const int64*)&p;
    return *(const float64*)&r;
}
#endif

#ifdef BANK
void main(tensor codes, tensor scales, LUT_PAR OUT_PAR, int P)
#elif defined(BLOCKS)
void main(tensor codes, tensor scales, LUT_PAR OUT_PAR, int EF, int EB)
#else
void main(tensor codes, tensor scales, LUT_PAR OUT_PAR, int EF)
#endif
{
    const int5 off = get_index_space_offset(), sz = get_index_space_size();
#ifndef W8
    const char256 LUT = v_i8_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), lut);
#endif
    const char256 ONES = 1;
#ifdef BANK
    const int TP = get_dim_size(codes, 2) / P;   // tiles of one piece
#endif
    for (int e = off[2]; e < off[2] + sz[2]; ++e) {
        for (int tt = off[1]; tt < off[1] + sz[1]; ++tt) {
#ifdef FP8
            const int NB = get_dim_size(scales, 1), n0 = 256 * (tt % TP), piece = tt / TP;
            float256 top, inv;
            top.v1 = 0.0f; top.v2 = 0.0f; top.v3 = 0.0f; top.v4 = 0.0f;
            inv = top;
#pragma nounroll
            for (int pass = 0; pass < 2; ++pass) {
#pragma nounroll
            for (int b = 0; b < NB; ++b) {
#else
            for (int b = off[0]; b < off[0] + sz[0]; ++b) {
#endif
                int5 sc = {0, b, tt, e, 0};
                const ushort128 s0 = v_u16_ld_tnsr_b(sc, scales); sc[0] = 128;
                const ushort128 s1 = v_u16_ld_tnsr_b(sc, scales);
                const float128 w01 = v_convert_f16_to_f32_all_b(*(half128*)&s0), w23 = v_convert_f16_to_f32_all_b(*(half128*)&s1);
                #pragma unroll 8
                for (int c = 0; c < BLK; ++c) {
                    const int col = BLK * b + c;
#ifdef W8
                    const char256 lv = v_i8_ld_tnsr_b(((int5){0, col, tt, e, 0}), codes);
#else
                    const uchar256 u = v_u8_ld_tnsr_b(((int5){128 * (col & 1), col >> 1, tt, e, 0}), codes, SW_UNPACK | SW_UNPCK_4_TO_8);
                    const uchar256 iu = u | 0x80;
                    const char256 lv = v_i8_shuffle_b(LUT, iu, 0, *(const char256*)&iu);
#endif
                    int256 acc; acc.v1 = 0; acc.v2 = 0; acc.v3 = 0; acc.v4 = 0;
                    acc = v_i8_mac_b(lv, ONES, acc);
                    float128 lo, hi;
                    lo.v1 = v_convert_i32_to_f32_b(acc.v1, SW_RHNE) * w01.v1;
                    lo.v2 = v_convert_i32_to_f32_b(acc.v2, SW_RHNE) * w01.v2;
                    hi.v1 = v_convert_i32_to_f32_b(acc.v3, SW_RHNE) * w23.v1;
                    hi.v2 = v_convert_i32_to_f32_b(acc.v4, SW_RHNE) * w23.v2;
                    const bfloat128 blo = v_convert_f32_to_bf16_all_b(lo, SW_RHNE), bhi = v_convert_f32_to_bf16_all_b(hi, SW_RHNE);
#ifdef FP8
#ifdef GU
                    const int row = col;
#else
                    const int row = 128 * (col >> 7) + 2 * (col & 63) + ((col >> 6) & 1);
#endif
                    const float128 x0 = convert_bfloat128_to_float128(blo, SW_LINEAR), x1 = convert_bfloat128_to_float128(bhi, SW_LINEAR);
                    if (pass == 0) {
                        top.v1 = v_f32_max_b(top.v1, v_f32_abs_b(x0.v1)); top.v2 = v_f32_max_b(top.v2, v_f32_abs_b(x0.v2));
                        top.v3 = v_f32_max_b(top.v3, v_f32_abs_b(x1.v1)); top.v4 = v_f32_max_b(top.v4, v_f32_abs_b(x1.v2));
                    } else {
                        float256 q;
                        q.v1 = x0.v1 * inv.v1; q.v2 = x0.v2 * inv.v2; q.v3 = x1.v1 * inv.v3; q.v4 = x1.v2 * inv.v4;
                        v_f8_st_tnsr(((int5){n0, row, e, piece, 0}), w, convert_float256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                    }
#elif defined(BANK)
#ifdef GU
                    const int5 gc = {128 * (tt % TP), col, e, tt / TP, 0};
                    const int5 uc = {128 * (TP + tt % TP), col, e, tt / TP, 0};
#else
                    const int row = 128 * (col >> 7) + 2 * (col & 63) + ((col >> 6) & 1);
                    const int5 gc = {256 * (tt % TP), row, e, tt / TP, 0};
                    const int5 uc = {256 * (tt % TP) + 128, row, e, tt / TP, 0};
#endif
                    v_bf16_st_tnsr(gc, w, blo);
                    v_bf16_st_tnsr(uc, w, bhi);
#elif defined(GU)
#ifdef BLOCKS
                    const int5 oc = {(e % EB) * EF + 128 * tt, col, e / EB, 0, 0};
#else
                    const int5 oc = {e * EF + 128 * tt, col, 0, 0, 0};
#endif
                    v_bf16_st_tnsr(oc, wg, blo);
                    v_bf16_st_tnsr(oc, wu, bhi);
#else
                    const int krow = e * EF + 128 * (col >> 7) + 2 * (col & 63) + ((col >> 6) & 1);
                    v_bf16_st_tnsr(((int5){256 * tt, krow, 0, 0, 0}), w2, blo);
                    v_bf16_st_tnsr(((int5){256 * tt + 128, krow, 0, 0, 0}), w2, bhi);
#endif
                }
            }
#ifdef FP8
                if (pass == 0) {
                    top.v1 = step_of(top.v1); top.v2 = step_of(top.v2); top.v3 = step_of(top.v3); top.v4 = step_of(top.v4);
                    float128 s0, s1;
                    s0.v1 = top.v1; s0.v2 = top.v2; s1.v1 = top.v3; s1.v2 = top.v4;
                    v_bf16_st_tnsr(((int5){n0, e, piece, 0, 0}), ws, convert_float128_to_bfloat128(s0, SW_LINEAR | SW_RHNE));
                    v_bf16_st_tnsr(((int5){n0 + 128, e, piece, 0, 0}), ws, convert_float128_to_bfloat128(s1, SW_LINEAR | SW_RHNE));
                    inv.v1 = over(top.v1); inv.v2 = over(top.v2); inv.v3 = over(top.v3); inv.v4 = over(top.v4);
                }
            }
#endif
        }
    }
}
