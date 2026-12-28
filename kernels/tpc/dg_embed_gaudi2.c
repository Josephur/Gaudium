// gaudium_dg_embed: raw token embedding gather for the DFlash2 drafter
// (no RMSNorm; the drafter consumes plain embed_tokens rows).
// in0 table bf16 {C, V}, in1 ids i32 {T}, out0 out bf16 {C, T}.
// C is a multiple of 128 (6656 = 52 * 128). index space {T}.

void main(tensor table, tensor ids, tensor out)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int C = get_dim_size(table, 0);
    const unsigned V = (unsigned)get_dim_size(table, 1);

    for (int t = idx[0]; t < idx[0] + isz[0]; ++t) {
        const int tok = s_i32_ld_g((__global__ int*)gen_addr(((int5){t, 0, 0, 0, 0}), ids));
        const int valid = ((unsigned)tok < V) ? 1 : 0;
        const int row = valid ? tok : 0;
        #pragma unroll 8
        for (int k = 0; k < C; k += 128) {
            const bfloat128 xb = valid ? v_bf16_ld_tnsr_b(((int5){k, row, 0, 0, 0}), table) : (bfloat128)0;
            v_bf16_st_tnsr(((int5){k, t, 0, 0, 0}), out, xb);
        }
    }
}
