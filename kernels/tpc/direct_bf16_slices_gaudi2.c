// Direct: a row-major BF16 matrix regrouped by equal slices of its columns, so that every slice
// is one dense block. A matrix product whose reduction is longer than one MME pass reads its left
// operand one slice of columns at a time; with more than one row such a slice is strided, and a
// strided read of a whole-buffer write is not a view the graph checks accept. Exact: bits move,
// nothing is computed.
//   in0  a    bf16 {K, M}       K columns innermost
//   out0 out  bf16 {W, M, S}    slice s is columns s*W .. s*W + W - 1 of every row, K = S * W
//   W a multiple of 128. One point is one block of 128 columns of one row.   scalar: W
void main(tensor a, tensor out, int width)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    for (int r = off[1]; r < off[1] + size[1]; ++r) {
        for (int i = off[0]; i < off[0] + size[0]; ++i) {
            const int k = 128 * i, s = k / width;
            const int5 from = {k, r, 0, 0, 0}, to = {k - s * width, r, s, 0, 0};
            v_bf16_st_tnsr(to, out, v_bf16_ld_tnsr_b(from, a));
        }
    }
}
