#ifndef DF_GQ
#define DF_GQ 4
#endif
// gaudium_df_post: re-layout of the DFlash2 attention output rows {128, DF_GQ*T, NKV} (row (h%DF_GQ)*T + t of group h/DF_GQ = head h) into the
// bf16 row {128*NQ, T} the o_proj GEMM reads (deinterleaving load, interleaving store: natural channel order). index space: NQ heads.
void main(tensor ao, tensor core, int T)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int end = idx[0] + isz[0];
    int h = idx[0];
    // The head stride is T. Copy independent heads together, including T=1.
    for (; h + 4 <= end; h += 4) {
        for (int t = 0; t < T; ++t) {
            float128 values[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int5 a = {0, ((h + j) % DF_GQ) * T + t, (h + j) / DF_GQ, 0, 0};
                values[j] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(a, ao));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v_bf16_st_tnsr(((int5){128 * (h + j), t, 0, 0, 0}), core, v_convert_f32_to_bf16_all_b(values[j]));
        }
    }
    for (; h < end; ++h)
        #pragma unroll 4
        for (int t = 0; t < T; ++t) {
            const int5 a = {0, (h % DF_GQ) * T + t, h / DF_GQ, 0, 0};
            v_bf16_st_tnsr(((int5){128 * h, t, 0, 0, 0}), core, v_convert_f32_to_bf16_all_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(a, ao))));
        }
}
