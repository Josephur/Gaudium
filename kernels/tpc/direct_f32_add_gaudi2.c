// Matching FP32 views with exactly 64 elements per point. The product
// has retired before this operation, so the add has an explicit rounding.
void main(tensor product, tensor residual, tensor y)
{
    const int first = get_index_space_offset()[0];
    const int end = first + get_index_space_size()[0];
    #pragma unroll 8
    for (int row = first; row < end; ++row) {
        const int5 p = {0, row, 0, 0, 0};
        const float64 v = v_f32_ld_tnsr_b(p, product);
        const float64 r = v_f32_ld_tnsr_b(p, residual);
        v_f32_st_tnsr(p, y, v + r);
    }
}
