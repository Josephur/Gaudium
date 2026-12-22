// Apply the per-output-channel scale after a full-K FP8 product: y = x * s per channel, one bf16 multiply per element.
// Each point owns one complete 128-channel interval and all rows of it, as before. With 8 or more rows, rows are
// processed 8 at a time with one coordinate register per row in flight (all loads, then all multiplies, then all
// stores), so the load -> multiply -> store chains overlap; the remaining rows take the one-row loop.
// -DIN_PLACE: one tensor is both read and overwritten. Every element is
// loaded before the same point stores it, and points own disjoint channels.
#ifdef IN_PLACE
void main(tensor y, tensor s, int rows)
#define x y
#else
void main(tensor x, tensor s, tensor y, int rows)
#endif
{
    const int5 off = get_index_space_offset();
    const int5 size = get_index_space_size();
    if (rows >= 8) {
        const int full = rows / 8;
        for (int b = off[0]; b < off[0] + size[0]; ++b) {
            const bfloat128 sv = v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s);
            int5 c0 = {128 * b, 0, 0, 0, 0};
            int5 c1 = {128 * b, 1, 0, 0, 0};
            int5 c2 = {128 * b, 2, 0, 0, 0};
            int5 c3 = {128 * b, 3, 0, 0, 0};
            int5 c4 = {128 * b, 4, 0, 0, 0};
            int5 c5 = {128 * b, 5, 0, 0, 0};
            int5 c6 = {128 * b, 6, 0, 0, 0};
            int5 c7 = {128 * b, 7, 0, 0, 0};
            for (int i = 0; i < full; ++i) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b(c0, x);
                const bfloat128 v1 = v_bf16_ld_tnsr_b(c1, x);
                const bfloat128 v2 = v_bf16_ld_tnsr_b(c2, x);
                const bfloat128 v3 = v_bf16_ld_tnsr_b(c3, x);
                const bfloat128 v4 = v_bf16_ld_tnsr_b(c4, x);
                const bfloat128 v5 = v_bf16_ld_tnsr_b(c5, x);
                const bfloat128 v6 = v_bf16_ld_tnsr_b(c6, x);
                const bfloat128 v7 = v_bf16_ld_tnsr_b(c7, x);
                const bfloat128 p0 = v_bf16_mul_b(v0, sv);
                const bfloat128 p1 = v_bf16_mul_b(v1, sv);
                const bfloat128 p2 = v_bf16_mul_b(v2, sv);
                const bfloat128 p3 = v_bf16_mul_b(v3, sv);
                const bfloat128 p4 = v_bf16_mul_b(v4, sv);
                const bfloat128 p5 = v_bf16_mul_b(v5, sv);
                const bfloat128 p6 = v_bf16_mul_b(v6, sv);
                const bfloat128 p7 = v_bf16_mul_b(v7, sv);
                v_bf16_st_tnsr(c0, y, p0); c0[1] += 8;
                v_bf16_st_tnsr(c1, y, p1); c1[1] += 8;
                v_bf16_st_tnsr(c2, y, p2); c2[1] += 8;
                v_bf16_st_tnsr(c3, y, p3); c3[1] += 8;
                v_bf16_st_tnsr(c4, y, p4); c4[1] += 8;
                v_bf16_st_tnsr(c5, y, p5); c5[1] += 8;
                v_bf16_st_tnsr(c6, y, p6); c6[1] += 8;
                v_bf16_st_tnsr(c7, y, p7); c7[1] += 8;
            }
            for (int t = full * 8; t < rows; ++t) {
                const int5 c = {128 * b, t, 0, 0, 0};
                v_bf16_st_tnsr(c, y, v_bf16_mul_b(v_bf16_ld_tnsr_b(c, x), sv));
            }
        }
        return;
    }
    for (int b = off[0]; b < off[0] + size[0]; ++b) {
        const bfloat128 sv = v_bf16_ld_tnsr_b(((int5){128 * b, 0, 0, 0, 0}), s);
        for (int t = 0; t < rows; ++t) {
            const int5 c = {128 * b, t, 0, 0, 0};
            v_bf16_st_tnsr(c, y, v_bf16_mul_b(v_bf16_ld_tnsr_b(c, x), sv));
        }
    }
}
