// One work item copies one packed BF16 head. The table row is the last tensor
// coordinate. Gaudi 2 extends that dimension's address calculation in the AGU.
void main(tensor table, tensor host, tensor indices, tensor output) {
    int5 start = get_index_space_offset();
    int5 end = start + get_index_space_size();
    for (int t = start[1]; t < end[1]; ++t) {
        for (int h = start[0]; h < end[0]; ++h) {
            int5 index = {h, t, 0, 0, 0};
            int slot = s_i32_ld_g(gen_addr(index, indices));
            int5 packed = {128 * h, t, 0, 0, 0};
            bfloat128 row;
            if (slot >= 0) {
                int5 source = {0, slot, 0, 0, 0};
                row = v_bf16_ld_tnsr_b(source, table);
            } else {
                row = v_bf16_ld_tnsr_b(packed, host);
            }
            v_bf16_st_tnsr(packed, output, row);
        }
    }
}
