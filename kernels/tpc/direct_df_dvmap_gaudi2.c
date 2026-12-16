// Direct DFlash2 drafter: draft-vocabulary rows to token ids. One point is
// one candidate: `ids[i] = table[rows[i]]`. All three operands are bound as
// flat views. A row outside the table gives token 0 and no table load is
// issued for it: a wrong candidate can only cost an acceptance.
void main(tensor table, tensor rows, tensor ids)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const unsigned count = get_dim_size(table, 0);
    for (int i = off[0]; i < off[0] + size[0]; ++i) {
        const int5 c = {i, 0, 0, 0, 0};
        const int row = s_i32_ld_g(gen_addr(c, rows));
        // TODO(rusty-bends-overhaul): Only a row of the table enables its load.
        const bool valid = (unsigned)row < count;
        const int id = s_i32_ld_g(gen_addr(((int5){row, 0, 0, 0, 0}), table), 0, 0, valid);
        s_i32_st_g(gen_addr(c, ids), id);
    }
}
