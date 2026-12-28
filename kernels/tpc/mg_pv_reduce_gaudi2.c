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

    // Split at head boundaries so row indexing needs just one division per box.
    const int end = idx[0] + isz[0];
    int g = idx[0] == 0 ? 0 : idx[0] / m;
    for (int first_row = idx[0]; first_row < end; ++g) {
        const int base = g * m;
        const int limit = s_i32_min(end - base, m);
        for (int r = first_row - base; r < limit; r += 2) {
            // Keep the two independent sums in tile order.
            float128 a, b;
            a.v1 = a.v2 = b.v1 = b.v2 = 0.f;
            const int next = s_i32_min(r + 1, limit - 1);
            #pragma unroll 2
            for (int t = 0; t < tiles; ++t) {
                const int5 p = {0, r, t, g, 0}, q = {0, next, t, g, 0};
                const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p, parts));
                const float128 y = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(q, parts));
                a = v_f32_add_x2_b(a, x.v1, x.v2);
                b = v_f32_add_x2_b(b, y.v1, y.v2);
            }
            v_bf16_st_tnsr(((int5){0, r, g, 0, 0}), ao, v_convert_f32_to_bf16_all_b(a));
            v_bf16_st_tnsr(((int5){0, next, g, 0, 0}), ao, v_convert_f32_to_bf16_all_b(b), 0, r + 1 < limit);
        }
        first_row = base + limit;
    }
}
