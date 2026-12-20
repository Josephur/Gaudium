// gaudium_mg_pv_reduce: sum the BF16 partial outputs of the K-chunked attention
// values product (mg Dense::attn_values tiles) into the BF16 attention output.
// Works in the deinterleaved domain of the bf16<->f32 "all" conversions
// (v1 = even channels, v2 = odd), so loads and the final store compose exactly
// like every other TPC kernel that consumes MME BF16 outputs.
// in0 parts bf16 {128, M, TILES, H}, out0 ao bf16 {128, M, H}.
// index space 1-D {H * M}: instance = head * M + row. scalars: TILES, M.

void main(tensor parts, tensor ao, int tiles, int m)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();

    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int g = pp / m;
        const int r = pp - g * m;

        float64 acc_e = (float64)0.0f;
        float64 acc_o = (float64)0.0f;
        for (int t = 0; t < tiles; ++t) {
            const float128 x = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b(((int5){0, r, t, g, 0}), parts));
            acc_e = acc_e + x.v1;
            acc_o = acc_o + x.v2;
        }
        float128 o;
        o.v1 = acc_e;
        o.v2 = acc_o;
        v_bf16_st_tnsr(((int5){0, r, g, 0, 0}), ao, v_convert_f32_to_bf16_all_b(o));
    }
}
