// gaudium_attn_kexp8: rows of an FP8 key cache widened to bf16, for the prompt tiles' QK products (their queries are bf16).
//  in0 keys fp8_143 {256, C, B} -> out0 bf16 {256, C, B}: every byte's value exactly, channel c of a row in element c.
// index space 2-D: dim0 = C / 16 (blocks of 16 rows), dim1 = B.
void main(tensor keys, tensor wide)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    for (int b = off[1]; b < off[1] + size[1]; ++b)
        for (int block = off[0]; block < off[0] + size[0]; ++block) {
#pragma clang loop unroll_count(8)
            for (int r = 0; r < 16; ++r) {
                int5 c = {0, block * 16 + r, b, 0, 0};
                const bfloat256 k = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(c, keys), SW_LINEAR);
                v_bf16_st_tnsr(c, wide, k.v1);
                c[0] = 128;
                v_bf16_st_tnsr(c, wide, k.v2);
            }
        }
}
