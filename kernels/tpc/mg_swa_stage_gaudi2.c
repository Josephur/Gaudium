// gaudium_mg_swa_stage: copy one SWA layer's K and V caches ({128, 2560, 2} bf16 each)
// into shared staging buffers so all 39 SWA layers share prefill attention DAGs.
// in0 src_k bf16 {128, 2560, 2}, in1 src_v bf16 {128, 2560, 2},
// out0 dst_k bf16 {128, 2560, 2}, out1 dst_v bf16 {128, 2560, 2}.
// index space 1-D {160} (each unit copies 16 rows x 2 heads of K and V).
void main(tensor src_k, tensor src_v, tensor dst_k, tensor dst_v)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    for (int blk = idx[0]; blk < idx[0] + isz[0]; ++blk) {
        const int r0 = blk * 16;
        for (int g = 0; g < 2; ++g) {
            for (int r = 0; r < 16; ++r) {
                const int5 c = {0, r0 + r, g, 0, 0};
                v_bf16_st_tnsr(c, dst_k, v_bf16_ld_tnsr_b(c, src_k));
                v_bf16_st_tnsr(c, dst_v, v_bf16_ld_tnsr_b(c, src_v));
            }
        }
    }
}
