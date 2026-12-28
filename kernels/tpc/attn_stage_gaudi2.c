// gaudium_attn_stage: the visible keys and values of a paired 512-row prompt tile's diagonal page, copied to one fixed place
// so that one set of diagonal attention programs serves every layer and page.
//  in0 cursor int32 {1}          the tile's first row position p, a multiple of the tile rows
//  in1 keys bf16 {256 H, R}      a layer's whole key cache: a row holds the H heads of a position
//  in2 values fp8 {256 H, R}     the layer's FP8 values, same rows
//  out0 skeys bf16 {256 H, 4096} rows 0 .. u - 1 of page p / 4096, u = p % 4096 + tile
//  out1 svalues fp8 {256 H, 4096} likewise
//  out2 line int32 {32}          word 0 = p % 4096, the staged page's cursor; the other words are not written
//  scalars: tile (rows of the tile), members (members of the index space), limit: a tile that starts limit or more keys
//           into its page copies and writes nothing (its page is computed in place)
// -DK8 build: the keys and their copy are fp8.
// Index space {members}: the 32-row blocks of every head below u are dealt out in turn, block w of head w % H to member
// w % members. Rows from u up are not written. A cursor that is negative, not a multiple of the tile, or puts the page past
// the cache writes nothing.
void main(tensor cursor, tensor keys, tensor values, tensor skeys, tensor svalues, tensor line, int tile, int members, int limit)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    int5 c = {0, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(c, cursor));
    const int rows = get_dim_size(skeys, 1);
    const int heads = get_dim_size(skeys, 0) >> 8;
    const int rel = pos & (rows - 1);
    const int u = rel + tile;
    const int page = pos / rows;
    if (pos < 0 || tile <= 0 || pos % tile != 0 || u > rows || rel >= limit || (page + 1) * rows > get_dim_size(keys, 1) ||
        (page + 1) * rows > get_dim_size(values, 1) || members <= 0)
        return;
    if (off[0] == 0) s_i32_st_g(gen_addr(c, line), rel);
    const int units = (u >> 5) * heads;
    if (!heads) return;
    // Walk the head and row-block coordinates with one carry per
    // stride. The inner copy never divides by the number of heads.
    const int blocks = members / heads, extra = members - blocks * heads;
    for (int m = off[0]; m < off[0] + size[0]; ++m) {
        int block = m / heads, head = m - block * heads;
        for (int w = m; w < units; w += members) {
            const int x = head << 8, r0 = block << 5;
            head += extra;
            block += blocks + (head >= heads);
            if (head >= heads) head -= heads;
            const int s0 = page * rows + r0;
#ifdef K8
            int5 s = {x, s0, 0, 0, 0}, d = {x, r0, 0, 0, 0};
#endif
#pragma clang loop unroll_count(32)
            for (int r = 0; r < 32; ++r) {
#ifdef K8
                s[1] = s0 + r; d[1] = r0 + r;
#else
                int5 s = {x, s0 + r, 0, 0, 0}, d = {x, r0 + r, 0, 0, 0};
#endif
                v_f8_st_tnsr(d, svalues, v_f8_ld_tnsr_b(s, values));
#ifdef K8
                v_f8_st_tnsr(d, skeys, v_f8_ld_tnsr_b(s, keys));
#else
                v_bf16_st_tnsr(d, skeys, v_bf16_ld_tnsr_b(s, keys));
                s[0] = x + 128; d[0] = x + 128;
                v_bf16_st_tnsr(d, skeys, v_bf16_ld_tnsr_b(s, keys));
                s[0] = x; d[0] = x;
#endif
            }
        }
    }
}
