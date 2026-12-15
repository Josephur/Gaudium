// Direct DFlash2 drafter: the embedding rows of a block's tokens. One point is
// one token: row `ids[r]` of the table, whole, becomes row `r` of the output.
// The hidden width is a multiple of 128. A token outside the table gives a
// zero row and no table load is issued for it.
void main(tensor table, tensor ids, tensor rows)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const unsigned vocab = get_dim_size(table, 1);
    const int width = get_dim_size(table, 0);
    const bfloat128 zero = 0;
    for (int r = off[0]; r < off[0] + size[0]; ++r) {
        const int token = s_i32_ld_g(gen_addr(((int5){r, 0, 0, 0, 0}), ids));
        // TODO(rusty-bends-overhaul): Only a token of the table enables its loads.
        const bool valid = (unsigned)token < vocab;
        for (int c = 0; c < width; c += 128) {
            const bfloat128 row =
                v_bf16_ld_tnsr_b(((int5){c, token, 0, 0, 0}), table, 0, zero, valid);
            v_bf16_st_tnsr(((int5){c, r, 0, 0, 0}), rows, row);
        }
    }
}
