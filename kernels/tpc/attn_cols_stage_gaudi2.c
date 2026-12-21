// attn_cols_stage: copy the keys of one cache block into the row order of an interleaved value cache.
// A value cache that stores key k of a 128-key block in row ((k & 63) << 1) | (k >> 6 & 1) gives a transposed value page with
// its columns in that order. The score product then needs the keys in the same order, so that row j of S^T and column j of
// V^T belong to the same key. This kernel writes that copy of K. It moves whole rows and changes no value.
// The programs that use the staged keys are shared between cache blocks, so the position of the block's first key travels with
// it: the 64 words of `org` are copied as they are (word 0 is that position).
//  in0 k bf16 {D, N, H}: N keys (a multiple of 128) of H heads, in position (or ring slot) order
//  in1 org int32 {64}
//  out0 ks bf16 {D, N, H}: the same rows, key k of each 128-key block in row ((k & 63) << 1) | (k >> 6 & 1) of the block
//  out1 orgs int32 {64}: a copy of org
// index space {N / 128, H}: one 128-key block of one head.
void main(tensor k, tensor org, tensor ks, tensor orgs)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int D = get_dim_size(k, 0);
    if (idx[0] == 0 && idx[1] == 0) {
        const int5 z = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(z, orgs, v_i32_ld_tnsr_b(z, org));
    }
    for (int h = idx[1]; h < idx[1] + isz[1]; ++h)
    for (int b = idx[0]; b < idx[0] + isz[0]; ++b)
    for (int d = 0; d < D; d += 128) {
        int5 lo = {d, b * 128, h, 0, 0}, hi = {d, b * 128 + 64, h, 0, 0}, o = {d, b * 128, h, 0, 0};
        #pragma clang loop unroll_count(4)
        for (int r = 0; r < 64; ++r) {
            const bfloat128 a = v_bf16_ld_tnsr_b(lo, k), c = v_bf16_ld_tnsr_b(hi, k);
            v_bf16_st_tnsr(o, ks, a); ++o[1];
            v_bf16_st_tnsr(o, ks, c); ++o[1];
            ++lo[1]; ++hi[1];
        }
    }
}
