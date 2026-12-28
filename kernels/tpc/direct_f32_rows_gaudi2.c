// Direct: the FP32 scores of a readout as BF16 rows, and the largest score of each row.
//
// A readout that is taken in blocks of columns leaves one matrix a block, each with all rows. The host's sampler takes a
// row in BF16 (rounded to nearest, ties to even), the greedy token is the first of the largest FP32 scores. This kernel
// writes both, so the FP32 scores stay on the card.
//
//   in0  x    f32  {W, T, B}       W columns of row T in block B; W a multiple of 128
//   out0 row  bf16 {W * B, T}      in token order
//   out1 best i32  {64, 3, B, T}   of the 64 lanes of the row's part in this block: the largest score (FP32 bits), the
//                                  number of the first vector that holds it (column = 64 * number + lane), and the
//                                  largest exponent field met (0x7F800000: some score is no finite number)
//   index space {B, T}: one block of one row a point.   scalar: W / 128
#include "direct_df_lanes.h"

void main(tensor x, tensor row, tensor best, int pairs)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const df_lanes lanes = df_lanes_init();
    for (int t = off[1]; t < off[1] + size[1]; ++t) {
        for (int b = off[0]; b < off[0] + size[0]; ++b) {
            float64 top = as_float(0xFF800000);
            int64 at = 0, exponent = 0;
            int5 c = {0, t, b, 0, 0}, o = {128 * pairs * b, t, 0, 0, 0};
            for (int i = 0; i < pairs; ++i) {
                const float64 first = v_f32_ld_tnsr_b(c, x);
                c[0] += 64;
                const float64 second = v_f32_ld_tnsr_b(c, x);
                c[0] += 64;
                const int64 bits0 = *(const int64 *)&first, bits1 = *(const int64 *)&second;

                exponent = v_i32_max_b(exponent, v_i32_max_b(bits0 & 0x7F800000, bits1 & 0x7F800000));
                at = v_i32_sel_grt_f32_b(first, top, 2 * i, at);
                top = v_f32_sel_grt_f32_b(first, top, first, top);
                at = v_i32_sel_grt_f32_b(second, top, 2 * i + 1, at);
                top = v_f32_sel_grt_f32_b(second, top, second, top);

                // Every dual group: its even lanes in the lower group, its odd lanes in the upper group.
                const int64 p0 = df_part(bits0, lanes), p1 = df_part(bits1, lanes);
                const int64 s0 = df_swap(p0, lanes), s1 = df_swap(p1, lanes);
                const int64 even = DF_FOLD_HALF(p0, s0, p1, s1, 0b01, 0b10);
                const int64 odd = DF_FOLD_HALF(s0, p0, s1, p1, 0b01, 0b10);
                float128 f;
                f.v1 = *(const float64 *)&even;
                f.v2 = *(const float64 *)&odd;
                v_bf16_st_tnsr(o, row, v_convert_f32_to_bf16_all_b(f, SW_RHNE));
                o[0] += 128;
            }
            int5 r = {0, 0, b, t, 0};
            v_i32_st_tnsr(r, best, *(const int64 *)&top);
            r[1] = 1;
            v_i32_st_tnsr(r, best, at);
            r[1] = 2;
            v_i32_st_tnsr(r, best, exponent);
        }
    }
}
