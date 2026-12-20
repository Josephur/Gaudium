// gaudium_mg_repack_a: split the attention probabilities into contiguous
// per-tile A matrices for the K-chunked values product. The MME product
// accepts only contiguous A tiles (row pitch == tile K), so each 8192-position
// tile of probs {MAX_CTX, M, H} is copied to a_tiles {8192, M, TILES, H}
// (head-major, so each head's tiles are contiguous).
// index space 1-D {H * M}: instance = head * M + row. scalars: TILES, M.

void main(tensor probs, tensor a_tiles, int tiles, int m)
{
    const int5 idx = get_index_space_offset();
    const int5 isz = get_index_space_size();
    const int L = get_dim_size(probs, 0);
    const int tile = L / tiles;

    for (int pp = idx[0]; pp < idx[0] + isz[0]; ++pp) {
        const int g = pp / m;
        const int r = pp - g * m;
        for (int t = 0; t < tiles; ++t) {
            for (int p0 = 0; p0 < tile; p0 += 128) {
                const bfloat128 v = v_bf16_ld_tnsr_b(((int5){t * tile + p0, r, g, 0, 0}), probs);
                v_bf16_st_tnsr(((int5){p0, r, t, g, 0}), a_tiles, v);
            }
        }
    }
}
