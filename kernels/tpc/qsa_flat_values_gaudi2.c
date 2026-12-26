// gaudium_qsa_flat_values: the first positions of a layer's V cache with every K/V head in one piece, so that one matrix product adds a
// row's values over all of them.
//  in0 vcache bf16 {256, C, NKV * nch}: chunk-major (position pos of head g at {pos % C, (pos / C) * NKV + g})
//  out0 flat bf16 {256, L, NKV}, L a multiple of C: the same rows, in the cache's order inside a 128-row page
//  scalars: lc (log2 C).   Index space {L / 32, NKV}: 32 rows a point.
//  -DV8 build: in0 vcache fp8_143, one byte vector a row, channel c in byte c. flat holds the BF16 values of its codes.
#ifdef V8
#define LD(x_, y_) const bfloat256 x_##y_ = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(a, vcache), SW_LINEAR); const bfloat128 x_ = x_##y_.v1, y_ = x_##y_.v2; a = a + next;
#else
#define LD(x_, y_) bfloat128 x_ = v_bf16_ld_tnsr_b(a, vcache), y_ = v_bf16_ld_tnsr_b(b, vcache); a = a + next; b = b + next;
#endif
void main(tensor vcache, tensor flat, int lc)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int NKV = get_dim_size(flat, 2);
    for (int g = idx[1]; g < idx[1] + isz[1]; ++g)
        for (int u = idx[0]; u < idx[0] + isz[0]; ++u) {
            const int q = 32 * u, ch = q >> lc;
            int5 a = {0, q - (ch << lc), ch * NKV + g, 0, 0}, o = {0, q, g, 0, 0};
            int5 b = a, d = o;
            b[0] = 128; d[0] = 128;
            const int5 next = {0, 1, 0, 0, 0};
            for (int k = 0; k < 32; k += 4) {
                LD(x0, y0)
                LD(x1, y1)
                LD(x2, y2)
                LD(x3, y3)
                v_bf16_st_tnsr(o, flat, x0); v_bf16_st_tnsr(d, flat, y0); o = o + next; d = d + next;
                v_bf16_st_tnsr(o, flat, x1); v_bf16_st_tnsr(d, flat, y1); o = o + next; d = d + next;
                v_bf16_st_tnsr(o, flat, x2); v_bf16_st_tnsr(d, flat, y2); o = o + next; d = d + next;
                v_bf16_st_tnsr(o, flat, x3); v_bf16_st_tnsr(d, flat, y3); o = o + next; d = d + next;
            }
        }
}
