// gaudium_attn_stage: the visible keys and values of a paired 512-row prompt tile's diagonal page, copied to one fixed place
// so that one set of diagonal attention programs serves every layer and page.
//  in0 cursor int32 {1}            the tile's first row position p, a multiple of the tile rows
//  in1 keys bf16 {256, 4096, B}    a layer's whole key cache, batch b = page x heads + head
//  in2 values fp8 {256, 4096, B}   the layer's retained FP8 values, same rows and batches
//  out0 skeys bf16 {256, 4096, H}  rows 0 .. u - 1 of every head of page p / 4096, u = p % 4096 + tile
//  out1 svalues fp8 {256, 4096, H} likewise
//  out2 line int32 {32}            word 0 = p % 4096, the staged page's cursor; the other words are not written
//  scalars: tile (rows of the tile), members (members of the index space), limit: a tile that starts limit or more keys
//           into its page copies and writes nothing (its page is computed in place)
// -DK8 build: the key cache is fp8 {256, 4096, B}, and out0 holds its bytes widened to bf16.
// Index space {members}: the 32-row blocks of every head below u are dealt out in turn, block w of head w % H to member
// w % members. Rows from u up are not written. A cursor that is negative, not a multiple of the tile, or puts the page past
// the cache writes nothing.
void main(tensor cursor, tensor keys, tensor values, tensor skeys, tensor svalues, tensor line, int tile, int members, int limit)
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    int5 c = {0, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(c, cursor));
    const int rows = get_dim_size(keys, 1);
    const int heads = get_dim_size(skeys, 2);
    const int rel = pos & (rows - 1);
    const int u = rel + tile;
    const int page = pos / rows;
    if (pos < 0 || tile <= 0 || pos % tile != 0 || u > rows || rel >= limit || (page + 1) * heads > get_dim_size(keys, 2) ||
        (page + 1) * heads > get_dim_size(values, 2) || members <= 0)
        return;
    if (off[0] == 0) s_i32_st_g(gen_addr(c, line), rel);
    const int units = (u >> 5) * heads;
    for (int m = off[0]; m < off[0] + size[0]; ++m)
        for (int w = m; w < units; w += members) {
            const int h = w % heads, r0 = (w / heads) << 5;
            int5 s = {0, r0, page * heads + h, 0, 0}, d = {0, r0, h, 0, 0};
#pragma clang loop unroll_count(8)
            for (int r = 0; r < 32; ++r) {
                s[1] = r0 + r; d[1] = r0 + r;
                s[0] = 0; d[0] = 0;
#ifdef K8
                const bfloat256 k = v_convert_f8_to_bf16_all_b(v_f8_ld_tnsr_b(s, keys), SW_LINEAR);
                const bfloat128 k0 = k.v1, k1 = k.v2;
                const minifloat256 v = v_f8_ld_tnsr_b(s, values);
#else
                const bfloat128 k0 = v_bf16_ld_tnsr_b(s, keys);
                const minifloat256 v = v_f8_ld_tnsr_b(s, values);
                s[0] = 128;
                const bfloat128 k1 = v_bf16_ld_tnsr_b(s, keys);
#endif
                v_bf16_st_tnsr(d, skeys, k0);
                v_f8_st_tnsr(d, svalues, v);
                d[0] = 128;
                v_bf16_st_tnsr(d, skeys, k1);
            }
        }
}
