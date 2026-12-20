// gaudium_mg_kv_stage: Stage one 16,384-key global KV chunk (K + two 8,192-key V halves)
// and its 64-element i32 chunk_start vector into shared staging buffers so all 13 global
// layers x 64 chunks (1,048,576 context) share a single prepared online-softmax compute DAG.
// in0 k_in bf16 {128, 16384, 2}, in1 v0_in bf16 {128, 8192, 2}, in2 v1_in bf16 {128, 8192, 2},
// in3 cs_in i32 {64},
// out0 k_out bf16 {128, 16384, 2}, out1 v0_out bf16 {128, 8192, 2}, out2 v1_out bf16 {128, 8192, 2},
// out3 cs_out i32 {64}.
// index space {256}.

void main(
    tensor k_in, tensor v0_in, tensor v1_in, tensor cs_in,
    tensor k_out, tensor v0_out, tensor v1_out, tensor cs_out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();

    if (idx[0] == 0) {
        const int64 cs = v_i32_ld_tnsr_b(((int5){0, 0, 0, 0, 0}), cs_in);
        v_i32_st_tnsr(((int5){0, 0, 0, 0, 0}), cs_out, cs);
    }

    for (int p = idx[0]; p < idx[0] + isz[0]; ++p) {
        const int k_base = p << 6; // 64 rows per point * 256 points = 16384
        const int v_base = p << 5; // 32 rows per point * 256 points = 8192
        for (int g = 0; g < 2; ++g) {
            for (int r = 0; r < 64; ++r) {
                const bfloat128 kv = v_bf16_ld_tnsr_b(((int5){0, k_base + r, g, 0, 0}), k_in);
                v_bf16_st_tnsr(((int5){0, k_base + r, g, 0, 0}), k_out, kv);
            }
            for (int r = 0; r < 32; ++r) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(((int5){0, v_base + r, g, 0, 0}), v0_in);
                v_bf16_st_tnsr(((int5){0, v_base + r, g, 0, 0}), v0_out, v0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b(((int5){0, v_base + r, g, 0, 0}), v1_in);
                v_bf16_st_tnsr(((int5){0, v_base + r, g, 0, 0}), v1_out, v1);
            }
        }
    }
}
