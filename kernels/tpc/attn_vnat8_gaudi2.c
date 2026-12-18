// Convert the prefill V cache to the row and channel order consumed by FP8 PV.
// Cache row bits [7,6:1,0] hold token bits [7,5:0,6]. The FP8 P row needs
// [6,5:0,7], hence the exchange of row bits 0 and 7.
#if defined(RETAINED)
void main(tensor cache, tensor tile, tensor out, float unit, int heads)
#elif defined(PAGES)
void main(tensor cache, tensor range, tensor out, float unit, int heads)
#elif defined(ROWS)
void main(tensor cache, tensor range, tensor out, float unit, int heads, int slot)
#else
void main(tensor cache, tensor out, float unit)
#endif
{
    const int5 off = get_index_space_offset(), size = get_index_space_size();
    const int dh = get_dim_size(cache, 0);
#if defined(PAGES)
    // A retained FP8 copy of a paged cache: convert pages range[0] through
    // range[1] of the whole layer. Batch b = page * heads + head, and the
    // index space's dim 1 covers the heads. Out-of-range pages write nothing.
    int5 at = {0, 0, 0, 0, 0};
    const int first = s_i32_ld_g(gen_addr(at, range));
    at[0] = 1;
    const int last = s_i32_ld_g(gen_addr(at, range));
    if (first < 0 || last < first || (last + 1) * heads > get_dim_size(cache, 2)) return;
    for (int page = first; page <= last; ++page)
        for (int b = page * heads + off[1]; b < page * heads + off[1] + size[1]; ++b)
#elif defined(ROWS)
    // A retained FP8 copy of a paged cache: convert the whole 512-row steps
    // that hold rows range[2 slot] up to range[2 slot + 1] of the whole
    // layer. Batch b = page * heads + head. The index space covers the 32
    // blocks of one step and the heads. A bad range writes nothing.
    int5 at = {2 * slot, 0, 0, 0, 0};
    if (slot < 0 || 2 * slot + 1 >= get_dim_size(range, 0)) return;
    const int first = s_i32_ld_g(gen_addr(at, range));
    at[0] = 2 * slot + 1;
    const int end = s_i32_ld_g(gen_addr(at, range));
    if (get_dim_size(cache, 1) != 4096 || first < 0 || end <= first ||
        ((end + 4095) >> 12) * heads > get_dim_size(cache, 2)) return;
    for (int step = first & ~511; step < end; step += 512)
        for (int b = (step >> 12) * heads + off[1], base = step & 4095;
             b < (step >> 12) * heads + off[1] + size[1]; ++b)
#elif defined(RETAINED)
    // The graph ends at this tile's final visible chunk. Rebuild all its rows,
    // including causal padding, from the first requested chunk through that end.
    int5 scalar = {1, 0, 0, 0, 0};
    int first = s_i32_ld_g(gen_addr(scalar, tile));
    int batches = get_dim_size(cache, 2);
    if (first < 0 || first >= batches / heads) return;
    for (int h = off[1]; h < off[1] + size[1]; ++h)
        for (int b = first * heads + h; b < batches; b += heads)
#else
    for (int b = off[1]; b < off[1] + size[1]; ++b)
#endif
        for (int block = off[0]; block < off[0] + size[0]; ++block) {
#if defined(ROWS)
            int src_block = base + block * 16;
#else
            int src_block = block * 16;
#endif
            int dst_block = (src_block & ~128) | ((src_block >> 7) & 1);
            for (int d = 0; d < dh; d += 256) {
                #pragma clang loop unroll_count(8)
                for (int lane = 0; lane < 16; ++lane) {
                    int5 src = {d, src_block + lane, b, 0, 0};
                    int5 dst = {d, dst_block + (lane & 14) + ((lane & 1) << 7), b, 0, 0};
                    bfloat256 value;
                    value.v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b(src, cache), (bfloat128)0.5f);
                    // A final 128-channel half reuses a valid load. The tensor descriptor clips the output row.
                    src[0] = s_i32_min(d + 128, dh - 128);
                    value.v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b(src, cache), (bfloat128)0.5f);
                    // The original cast multiplies the halved BF16 value by one.
                    // Passing the unit as a scalar preserves that multiply's treatment of subnormals.
                    value.v1 = v_bf16_mul_b(value.v1, (bfloat128)unit);
                    value.v2 = v_bf16_mul_b(value.v2, (bfloat128)unit);
                    v_f8_st_tnsr(dst, out, convert_bfloat256_to_minifloat256(value, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                }
            }
        }
}
