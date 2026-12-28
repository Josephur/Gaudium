// Two BF16 tensors side by side, row by row (Direct engines): out {A + B, T} = [a {A, T} | b {B, T}].
// Widths are multiples of 128. Flat views of one row join two tensors one after the other.
// index space {(A + B) / 128, T}.
void main(tensor a, tensor b, tensor out)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const int A = get_dim_size(a, 0) / 128;
    for (int t = off[1]; t < off[1] + size[1]; ++t)
        #pragma unroll 8
        for (int i = off[0]; i < off[0] + size[0]; ++i) {
            const int5 c = {128 * i, t, 0, 0, 0}, cb = {128 * (i - A), t, 0, 0, 0};
            const bfloat128 v = i < A ? v_bf16_ld_tnsr_b(c, a) : v_bf16_ld_tnsr_b(cb, b);
            v_bf16_st_tnsr(c, out, v);
        }
}
