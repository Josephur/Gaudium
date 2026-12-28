// Direct DFlash2 drafter: draft-vocabulary rows to token ids. One point is
// one candidate: `ids[i] = table[rows[i]]`. All three operands are bound as
// flat views. A row outside the table gives token 0 and no table load is
// issued for it: a wrong candidate can only cost an acceptance.
void main(tensor table, tensor rows, tensor ids)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const unsigned count = get_dim_size(table, 0);
    const int end = off[0] + size[0];
    for (int base = off[0]; base < end; base += 8) {
        int row[8], id[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int5 c = {base + j, 0, 0, 0, 0};
            row[j] = s_i32_ld_g(gen_addr(c, rows), 0, 0, base + j < end);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            // TODO(rusty-bends-overhaul): Only a row of the table enables its load.
            const bool valid = (base + j < end) & ((unsigned)row[j] < count);
            const int5 c = {row[j], 0, 0, 0, 0};
            id[j] = s_i32_ld_g(gen_addr(c, table), 0, 0, valid);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int5 c = {base + j, 0, 0, 0, 0};
            s_i32_st_g(gen_addr(c, ids), id[j], 0, base + j < end);
        }
    }
}
