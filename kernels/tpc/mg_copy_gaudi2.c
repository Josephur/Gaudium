// gaudium_mg_copy: plain BF16 copy {C, T} -> {C, T} (hidden-state taps and
// other span-to-span moves). C is a multiple of 128. index space {T}.

void main(tensor x, tensor y)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int C = get_dim_size(x, 0);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        for (int k = 0; k < C; k += 128) {
            const bfloat128 v = v_bf16_ld_tnsr_b(((int5){k, t, 0, 0, 0}), x);
            v_bf16_st_tnsr(((int5){k, t, 0, 0, 0}), y, v);
        }
    }
}
