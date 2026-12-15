// Apply the per-output-channel scale after a full-K FP8 product.
// The product was stored once in BF16. Each scale is an exactly
// representable power of two and is shared across all the input rows.
// TODO(rusty-bends-overhaul): each point owns one complete 128-channel
// interval, and the verified views cover all rows of that interval.
void main(tensor x, tensor s, tensor y, int rows)
{
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    for (int b = off[0]; b < off[0] + size[0]; ++b) {
        const bfloat128 sv = v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s);
        for (int t = 0; t < rows; ++t) {
            const int5 c = {128 * b, t, 0, 0, 0};
            bfloat128 v = v_bf16_mul_b(v_bf16_ld_tnsr_b(c, x), sv);
            v_bf16_st_tnsr(c, y, v);
        }
    }
}
