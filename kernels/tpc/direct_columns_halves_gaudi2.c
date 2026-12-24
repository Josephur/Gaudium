// Direct: the two halves of the columns of a matrix as matrices of their own, one behind the other,
// so each can be the whole input of a product.
//   in0  x bf16 {K, T}         K a multiple of 1024
//   out0 y bf16 {K / 2, T, 2}
//   index space {T}: one point is one row.   scalar: K / 2
void main(tensor x, tensor y, int cols)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    for (int j = 0; j < 2; ++j)
        for (int t = off[0]; t < off[0] + size[0]; ++t) {
            int5 a0 = {cols * j, t, 0, 0, 0}, a1 = {cols * j + 128, t, 0, 0, 0}, a2 = {cols * j + 256, t, 0, 0, 0}, a3 = {cols * j + 384, t, 0, 0, 0};
            int5 b0 = {0, t, j, 0, 0}, b1 = {128, t, j, 0, 0}, b2 = {256, t, j, 0, 0}, b3 = {384, t, j, 0, 0};
            const int5 step = {512, 0, 0, 0, 0};
#pragma loop_taken
            for (int i = 0; i < cols; i += 512) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(a0, x), v1 = v_bf16_ld_tnsr_b(a1, x), v2 = v_bf16_ld_tnsr_b(a2, x), v3 = v_bf16_ld_tnsr_b(a3, x);
                a0 = a0 + step; a1 = a1 + step; a2 = a2 + step; a3 = a3 + step;
                v_bf16_st_tnsr(b0, y, v0); v_bf16_st_tnsr(b1, y, v1); v_bf16_st_tnsr(b2, y, v2); v_bf16_st_tnsr(b3, y, v3);
                b0 = b0 + step; b1 = b1 + step; b2 = b2 + step; b3 = b3 + step;
            }
        }
}
