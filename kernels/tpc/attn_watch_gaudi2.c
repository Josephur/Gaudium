// gaudium_attn_watch: what the context radar multiplies with the keys of a position, for T tokens of attention over K/V rows that hold
//   every head: channel c of a token's row is SCALE x the sum of channel c over the query heads of its K/V head. The radar adds the
//   products of every head, so this one row gives it what the rows of all of them would.
//  in0  q {DH J, HEADS T}   attn_rows' queries: row h T + t, its own channels among the J K/V heads that share a product, zeros elsewhere
//  out0 {W, T}              W = the channels of a row of the key cache
//  scalars: T, ROWS (the query heads of J K/V heads), SCALE (f32)
// Builds: bf16, or -DQ8: FP8 in and out (clipped).
// Index space {vectors of W, T}: every point is one 256-byte vector.
void main(tensor q, tensor out, int T, int ROWS, float scale)
{
#ifdef Q8
#define V 256
#else
#define V 128
#endif
    const int5 idx = get_index_space_offset();
    const int5 end = idx + get_index_space_size();
    const int wide = get_dim_size(q, 0);
    for (int c = idx[0]; c < end[0]; ++c) {
        int group = 0, col = c * V;
        while (col >= wide) { col -= wide; ++group; }
        for (int t = idx[1]; t < end[1]; ++t) {
            int5 at = {col, group * ROWS * T + t, 0, 0, 0}, to = {c * V, t, 0, 0, 0};
#ifdef Q8
            bfloat256 sum = {0};
            // rows of 128 channels: the next K/V head fills the upper half
            int5 up = {0, (group + 1) * ROWS * T + t, 0, 0, 0};
            for (int h = 0; h < ROWS; ++h, at[1] += T, up[1] += T) {
                bfloat256 x = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(at, q), SW_LINEAR);
                if (wide < V) { const bfloat256 y = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(up, q), SW_LINEAR); x.v2 = y.v1; }
                sum.v1 = v_bf16_add_b(sum.v1, x.v1); sum.v2 = v_bf16_add_b(sum.v2, x.v2);
            }
            sum.v1 = v_bf16_mul_b(sum.v1, (bfloat128)(bfloat)scale); sum.v2 = v_bf16_mul_b(sum.v2, (bfloat128)(bfloat)scale);
            v_f8_st_tnsr(to, out, v_convert_bf16_to_f8_all_b(sum, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
#else
            float128 sum = {0};
            for (int h = 0; h < ROWS; ++h, at[1] += T) {
                const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, q));
                sum.v1 = sum.v1 + x.v1; sum.v2 = sum.v2 + x.v2;
            }
            sum.v1 = sum.v1 * scale; sum.v2 = sum.v2 * scale;
            v_bf16_st_tnsr(to, out, v_convert_f32_to_bf16_all_b(sum));
#endif
        }
    }
}
