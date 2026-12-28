// gaudium_lbf16_tile_join: reassemble contiguous PerTile MME BF16 outputs
// `src [128, (M * N) / 128]` (tile k of width w_k laid out row-major as `[w_k, M]`
// at element offset `tile_off * M`) into row-major `dst [N, M]` BF16.
//
// Scalar parameter:
//   main_w: full tile width in BF16 elements (multiple of 128, > 0).
//           Tiles 0..n_full-1 have width `main_w`; an optional last tile has
//           width `N - n_full * main_w` (also a multiple of 128).
// Index space: `[N / 128, M, 1, 1, 1]` with any valid box partitioning.

void main(tensor src, tensor dst, int main_w)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int N = get_dim_size(dst, 0);
    const int M = get_dim_size(dst, 1);
    const int n_vecs = N >> 7;

    const int v_start = idx[0];
    int v_end = v_start + isz[0];
    if (v_end > n_vecs) {
        v_end = n_vecs;
    }
    const int r_start = idx[1];
    int r_end = r_start + isz[1];
    if (r_end > M) {
        r_end = M;
    }
    if (v_start >= v_end || r_start >= r_end) {
        return;
    }

    // Intersect this box with one MME tile at a time. Both views are
    // contiguous within each row of the intersection, including the tail.
    const int width = main_w >> 7;
    int tile = v_start == 0 ? 0 : (v_start / width) * width;
    for (; tile < v_end; tile += width) {
        const int stride = s_i32_min(width, n_vecs - tile);
        const int begin = s_i32_max(tile, v_start);
        const int end = s_i32_min(tile + stride, v_end);
        int row = tile * M + (begin - tile) + r_start * stride;
        // When a box spans fewer than four vectors, unroll across rows.
        if (end - begin < 4) {
            for (int v = begin; v < end; ++v) {
                int source = row + v - begin;
#pragma unroll 4
                for (int r = r_start; r < r_end; ++r) {
                    const bfloat128 val = v_bf16_ld_tnsr_b((int5){0, source, 0, 0, 0}, src);
                    v_bf16_st_tnsr((int5){128 * v, r, 0, 0, 0}, dst, val);
                    source += stride;
                }
            }
            continue;
        }
        for (int r = r_start; r < r_end; ++r) {
            int5 from = {0, row, 0, 0, 0};
            int5 to = {128 * begin, r, 0, 0, 0};
#pragma unroll 4
            for (int v = begin; v < end; ++v) {
                const bfloat128 val = v_bf16_ld_tnsr_b(from, src);
                v_bf16_st_tnsr(to, dst, val);
                from[1]++;
                to[0] += 128;
            }
            row += stride;
        }
    }
}
