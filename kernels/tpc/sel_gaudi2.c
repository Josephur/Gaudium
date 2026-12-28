// gaudium_sel: out[j] = tok[0, idx[0] + j] for j < M (M = size of out). Picks row `a` of an argmax output {1, N} as a
// {1} ids tensor for the next MTP pass (idx = a), or flattens {1, N} -> {N} (idx = zero, M = N). Scalar, one TPC.
void main(tensor tok, tensor idx, tensor out)
{
    int5 c = {0, 0, 0, 0, 0}, ct = {0, 0, 0, 0, 0};
    const int M = get_dim_size(out, 0);
    const int base = s_i32_ld_g(gen_addr(c, idx));
    if (M == 1) {
        ct[1] = base;
        s_i32_st_g(gen_addr(c, out), s_i32_ld_g(gen_addr(ct, tok)));
        return;
    }
    __global__ int* dst = (__global__ int*)gen_addr(c, out);
    int j = 0;
    for (; j + 4 <= M; j += 4) {
        int ids[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ids[i] = s_i32_ld_g(gen_addr((int5){0, base + j + i, 0, 0, 0}, tok));
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s_i32_st_g_inc(&dst, ids[i]);
    }
    for (; j < M; ++j) {
        ct[1] = base + j;
        s_i32_st_g_inc(&dst, s_i32_ld_g(gen_addr(ct, tok)));
    }
}
