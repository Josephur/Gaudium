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

    const int col0 = v_start << 7;
    int tile_off = (col0 / main_w) * main_w;
    int tile_end = tile_off + main_w;
    if (tile_end > N) {
        tile_end = N;
    }
    int tile_w = tile_end - tile_off;
    int in_col = col0 - tile_off;

    for (int v = v_start; v < v_end; ++v) {
        const int col = v << 7;
        if (col >= tile_end) {
            tile_off = tile_end;
            tile_end = tile_off + main_w;
            if (tile_end > N) {
                tile_end = N;
            }
            tile_w = tile_end - tile_off;
            in_col = 0;
        }
        const int base_vec = (tile_off * M + in_col) >> 7;
        const int stride_vec = tile_w >> 7;
        int src_vec = base_vec + r_start * stride_vec;
        for (int r = r_start; r < r_end; ++r) {
            const bfloat128 val = v_bf16_ld_tnsr_b(((int5){0, src_vec, 0, 0, 0}), src);
            v_bf16_st_tnsr(((int5){col, r, 0, 0, 0}), dst, val);
            src_vec += stride_vec;
        }
        in_col += 128;
    }
}
