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
#ifdef GU
#define OUT_PAR tensor wg, tensor wu
#else
#define OUT_PAR tensor w2
#endif

#ifdef BLOCKS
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
    for (int e = off[2]; e < off[2] + sz[2]; ++e) {
        for (int tt = off[1]; tt < off[1] + sz[1]; ++tt) {
            for (int b = off[0]; b < off[0] + sz[0]; ++b) {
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
#ifdef GU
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
        }
    }
}
