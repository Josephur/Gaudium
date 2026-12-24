// Qwen4 BF16 K=0. Fuse the token gather and four-input hc_expand.
// Each point loads one 128-channel block once for all four streams.
// -DPLACED: the table has 2048 rows of pictures behind the vocabulary, and an ID is that of any row of it.
#ifdef PLACED
#define ROWS (248320 + 2048)
#else
#define ROWS 248320
#endif
void main(tensor table, tensor ids, tensor residual)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const int token = s_i32_ld_g(gen_addr(((int5){0, 0, 0, 0, 0}), ids));
    for (int b = off[0]; b < off[0] + size[0]; ++b) {
        // The caller rejects invalid tokens. Never issue a table load for one.
        // TODO(rusty-bends-overhaul): 16 disjoint blocks cover each 2048-channel stream.
        bfloat128 row = 0;
        if ((unsigned)token < (unsigned)ROWS) {
            row = v_bf16_ld_tnsr_b(((int5){128 * b, token, 0, 0, 0}), table);
        }
        for (int stream = 0; stream < 4; ++stream) {
            int5 dst = {2048 * stream + 128 * b, 0, 0, 0, 0};
            v_bf16_st_tnsr(dst, residual, row);
        }
    }
}
