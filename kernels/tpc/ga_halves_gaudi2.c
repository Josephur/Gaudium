// gaudium_ga_halves: rows of 256 H bytes apart into rows of 256, bytes 256 j.. of batch b in batch H b + j, as they are.
// The matrix engine's row loop over FP8 values (Fp32Gemm::with_split_loop) takes 256 columns; a Gemma 4 global head has 512.
//  in0 x u8 {256 H, C, B}   out0 y u8 {256, C, H B}.   scalars: H.   index space {C / 64, B}: 64 rows a point
void main(tensor x, tensor y, int H)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int row0 = 64 * idx[0], row1 = 64 * (idx[0] + isz[0]);
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b)
        for (int j = 0; j < H; ++j)
            for (int r = row0; r < row1; r += 4) {
                int5 i0 = {256 * j, r, b, 0, 0}, i1 = {256 * j, r + 1, b, 0, 0}, i2 = {256 * j, r + 2, b, 0, 0}, i3 = {256 * j, r + 3, b, 0, 0};
                int5 o0 = {0, r, H * b + j, 0, 0}, o1 = {0, r + 1, H * b + j, 0, 0}, o2 = {0, r + 2, H * b + j, 0, 0}, o3 = {0, r + 3, H * b + j, 0, 0};
                const uchar256 v0 = v_u8_ld_tnsr_b(i0, x), v1 = v_u8_ld_tnsr_b(i1, x), v2 = v_u8_ld_tnsr_b(i2, x), v3 = v_u8_ld_tnsr_b(i3, x);
                v_u8_st_tnsr(o0, y, v0); v_u8_st_tnsr(o1, y, v1); v_u8_st_tnsr(o2, y, v2); v_u8_st_tnsr(o3, y, v3);
            }
}
