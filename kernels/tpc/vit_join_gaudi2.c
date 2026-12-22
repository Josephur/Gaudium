// vit_join: the heads' outputs side by side again.   in0 a bf16 {128, N, H}   out0 o bf16 {128 H, N}.   index space {N}
void main(tensor a, tensor o)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int H = get_dim_size(a, 2);
    for (int n = idx[0]; n < idx[0] + isz[0]; ++n)
    for (int h = 0; h < H; ++h)
        v_bf16_st_tnsr(((int5){128 * h, n, 0, 0, 0}), o, v_bf16_ld_tnsr_b(((int5){0, n, h, 0, 0}), a));
}
