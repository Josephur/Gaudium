// attn_cols_fold: add the partial value products of one page program to the running sums of a prompt tile's attention pass.
// attn_cols_exp keeps one fixed reference for every block, so the partial products (and the row sums in their last channel)
// of all blocks of a row simply add.
//  in0 part f32 {R, C, B, P}: P partial products, C channels (the last one holds the row sums), one lane per query row
//  out0 acc f32 {R, C, B}: read and rewritten; with first = 1 it is only written (the pass's first program)
// index space {C, B}. scalar: first.
void main(tensor part, tensor acc, int first)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int R = get_dim_size(part, 0), P = get_dim_size(part, 3);
    for (int b = idx[1]; b < idx[1] + isz[1]; ++b)
    for (int ch = idx[0]; ch < idx[0] + isz[0]; ++ch) {
        int r = 0;
        for (; r + 256 <= R; r += 256) {
            // Four vectors per step: the loads of acc come before its stores.
            float64 x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
            int5 c = {r, ch, b, 0, 0};
            if (!first) {
                x0 = v_f32_ld_tnsr_b(c, acc); c[0] += 64; x1 = v_f32_ld_tnsr_b(c, acc); c[0] += 64;
                x2 = v_f32_ld_tnsr_b(c, acc); c[0] += 64; x3 = v_f32_ld_tnsr_b(c, acc);
            }
            for (int p = 0; p < P; ++p) {
                int5 q = {r, ch, b, p, 0};
                x0 = x0 + v_f32_ld_tnsr_b(q, part); q[0] += 64; x1 = x1 + v_f32_ld_tnsr_b(q, part); q[0] += 64;
                x2 = x2 + v_f32_ld_tnsr_b(q, part); q[0] += 64; x3 = x3 + v_f32_ld_tnsr_b(q, part);
            }
            c[0] = r;
            v_f32_st_tnsr(c, acc, x0); c[0] += 64; v_f32_st_tnsr(c, acc, x1); c[0] += 64;
            v_f32_st_tnsr(c, acc, x2); c[0] += 64; v_f32_st_tnsr(c, acc, x3);
        }
        if (r + 128 <= R) {
            float64 x0 = 0.f, x1 = 0.f;
            int5 c = {r, ch, b, 0, 0};
            if (!first) {
                x0 = v_f32_ld_tnsr_b(c, acc); c[0] += 64; x1 = v_f32_ld_tnsr_b(c, acc);
            }
            for (int p = 0; p < P; ++p) {
                int5 q = {r, ch, b, p, 0};
                x0 = x0 + v_f32_ld_tnsr_b(q, part); q[0] += 64; x1 = x1 + v_f32_ld_tnsr_b(q, part);
            }
            c[0] = r;
            v_f32_st_tnsr(c, acc, x0); c[0] += 64; v_f32_st_tnsr(c, acc, x1);
        }
    }
}
