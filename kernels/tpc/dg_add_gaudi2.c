// gaudium_dg_add: BF16 residual add {C, T}: y = bf16(f32(x) + f32(res)).
// C is a multiple of 128. index space {T}.

void main(tensor x, tensor res, tensor y)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int C = get_dim_size(x, 0);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        #pragma unroll 4
        for (int block = 0; block < C / 128; ++block) {
            const int k = block * 128;
            const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k, t, 0, 0, 0}), x));
            const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(((int5){k, t, 0, 0, 0}), res));
            const float128 o = v_f32_add_x2_b(a, b.v1, b.v2);
            v_bf16_st_tnsr(((int5){k, t, 0, 0, 0}), y, v_convert_f32_to_bf16_all_b(o));
        }
    }
}
