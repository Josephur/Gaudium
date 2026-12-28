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
        // For each group the two halves of K and the two V tensors all
        // advance by one 128-element row. Reuse the V address for both halves.
        for (int g = 0; g < 2; ++g) {
            int5 kl = {0, p * 64, g, 0, 0};
            int5 kh = {0, p * 64 + 32, g, 0, 0};
            int5 v = {0, p * 32, g, 0, 0};
#pragma unroll 32
            for (int r = 0; r < 32; ++r) {
                const bfloat128 k0 = v_bf16_ld_tnsr_b(kl, k_in);
                const bfloat128 k1 = v_bf16_ld_tnsr_b(kh, k_in);
                const bfloat128 v0 = v_bf16_ld_tnsr_b(v, v0_in);
                const bfloat128 v1 = v_bf16_ld_tnsr_b(v, v1_in);
                v_bf16_st_tnsr(kl, k_out, k0);
                v_bf16_st_tnsr(kh, k_out, k1);
                v_bf16_st_tnsr(v, v0_out, v0);
                v_bf16_st_tnsr(v, v1_out, v1);
                kl[1] += 1;
                kh[1] += 1;
                v[1] += 1;
            }
        }
    }
}
